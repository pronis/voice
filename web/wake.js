/* wake.js — "hey jarvis" presses the microphone button, and quiet releases it.

   One copy for every page with a microphone button (D.135 of the composition): the cockpit
   serves this directory as `/wake/`, the guest app ships it in `public/wake/`.
   The phrase is spotted here, on the device, by the worker beside this file;
   nothing leaves the device until the page's own recorder starts.

   The page keeps its recorder. This module only says when to start it
   (`onWake`) and, for a recording it started, when to stop it (`onQuiet`):

     const wake = createWake({ onWake: () => recorder.start(), onQuiet: () => recorder.stop() });
     wake.arm();        // opens the microphone, spots the phrase
     wake.setQuiet(4);  // seconds of quiet that end a woken recording
     wake.release();    // the recording ended some other way (a press): spot again
     wake.disarm();     // microphone closed, spotter freed
     wake.stream        // the open MediaStream while armed: record on it, never stop its tracks

   `onWake` returning false declines the wake (the page is already recording).
   `report(state, detail)` draws it: "loading", "armed", "awake", "off", "error". */

//: The phrase as the spotter's model spells it: sentencepiece pieces of
//: "HEY JARVIS" against the model's bpe.model, then the label. voice's
//: `sherpa_kws.keyword_line` computes the same line; test_web.py holds them equal.
export const KEYWORDS = "▁HE Y ▁JA R VI S @HEY_JARVIS";
//: The settings voice measured: 91% recall, 0 of 120 near-misses (D.3).
export const SCORE = 2.0;
export const THRESHOLD = 0.1;

export const QUIET_CHOICES = [2, 3, 4, 6, 8];
export const DEFAULT_QUIET_S = 4;

//: Quiet is a block under this many times the room's noise floor...
const FLOOR_FACTOR = 3;
//: ...and never under this (-50 dBFS): a silent line-in would otherwise make
//: its own hiss count as speech.
const MIN_GATE = 0.003;

/** The room's level, tracked while armed: falls fast to a quieter block, rises
    slowly toward a louder one, so speech barely lifts it and a fan settles it. */
export function nextFloor(floor, rms) {
  if (floor === null) return rms;
  return rms < floor ? floor * 0.9 + rms * 0.1 : floor * 0.995 + rms * 0.005;
}

export function gateFor(floor) {
  return Math.max((floor || 0) * FLOOR_FACTOR, MIN_GATE);
}

export function rmsOf(samples) {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / (samples.length || 1));
}

/** Seconds of quiet so far after this block: reset by any block over the gate. */
export function nextQuiet(quietS, rms, gate, blockS) {
  return rms > gate ? 0 : quietS + blockS;
}

export function createWake({ onWake, onQuiet, report = () => {}, base = new URL(".", import.meta.url) }) {
  let quietLimit = DEFAULT_QUIET_S;
  let state = "off"; // off | loading | armed | awake
  let open = null; // {stream, ctx, source, tap}
  let worker = null;
  let floor = null;
  let quietS = 0;

  function set(next, detail) {
    state = next;
    report(next, detail);
  }

  function fail(message) {
    disarm();
    set("error", message);
  }

  function startWorker() {
    worker = new Worker(new URL("wake-worker.js", base));
    worker.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === "ready") {
        if (state === "loading") set("armed");
      } else if (msg.type === "error") {
        fail(`Wake word: ${msg.message}`);
      } else if (msg.type === "wake" && state === "armed") {
        if (onWake() === false) return;
        quietS = 0;
        set("awake");
      }
    };
    worker.onerror = (event) => fail(`Wake word: ${event.message || "the spotter did not load"}`);
    worker.postMessage({ type: "config", keywords: KEYWORDS, score: SCORE, threshold: THRESHOLD });
  }

  async function arm() {
    if (state !== "off" && state !== "error") return;
    set("loading");
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      set("error", `No microphone for the wake word: ${err.message}`);
      return;
    }
    if (state !== "loading") { // disarmed while the permission was asked
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    const ctx = new AudioContext();
    const source = ctx.createMediaStreamSource(stream);
    // ScriptProcessor, as avatar/mic.js: a worklet is a second module fetched at
    // runtime for no gain at one block every few hundred milliseconds.
    const tap = ctx.createScriptProcessor(4096, 1, 1);
    tap.onaudioprocess = (e) => {
      const samples = new Float32Array(e.inputBuffer.getChannelData(0));
      const rms = rmsOf(samples);
      if (state === "armed") {
        floor = nextFloor(floor, rms);
        worker.postMessage({ type: "audio", rate: ctx.sampleRate, samples }, [samples.buffer]);
      } else if (state === "awake") {
        quietS = nextQuiet(quietS, rms, gateFor(floor), samples.length / ctx.sampleRate);
        if (quietS >= quietLimit) {
          release();
          onQuiet();
        }
      }
    };
    source.connect(tap);
    tap.connect(ctx.destination);
    open = { stream, ctx, source, tap };
    startWorker();
  }

  function release() {
    if (state !== "awake") return;
    // A fresh stream: what the spotter half-heard before the wake is stale now.
    worker.postMessage({ type: "reset" });
    set("armed");
  }

  function disarm() {
    if (open) {
      const { stream, ctx, source, tap } = open;
      open = null;
      tap.onaudioprocess = null;
      source.disconnect();
      tap.disconnect();
      // Every track stopped: the browser's recording light must go out with the setting.
      for (const track of stream.getTracks()) track.stop();
      ctx.close();
    }
    if (worker) { worker.terminate(); worker = null; }
    floor = null;
    if (state !== "off") set("off");
  }

  return {
    arm,
    disarm,
    release,
    setQuiet(seconds) { quietLimit = seconds; },
    get state() { return state; },
    // The open microphone, so the page's recorder can start on it at the wake instead of
    // asking for a second capture, which costs a device open and the words said meanwhile.
    get stream() { return open?.stream ?? null; },
  };
}
