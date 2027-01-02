# voice

Pronis voice, two capabilities over one set of engine seams:

1. **The live turn** — VAD → STT → core → streaming TTS with barge-in, file-transport testable (no audio hardware needed for tests). Blueprint slot 10; the core is just the chat-completions URL it talks to.
2. **Batch voice-note transcription** — an idle-time background job that fills in the transcripts of a texting vault's voice notes.

Both are CPU-first.

Part of Pronis — OpenJarvis (fork: the engine) is the core; this is a sidecar. Build-week rules: `pronis/RULES.md`.

## The turn

```
WAV in ──▶ wake word ──▶ Silero VAD ──▶ faster-whisper ──▶ /v1/chat/completions ──▶ Kokoro ──▶ WAV out
                              ▲                                                       │
                              └──────── speech here cancels synthesis ────────────────┘
```

`VoicePipeline.run_turn(frames)` (`src/voice/pipeline.py`) is the loop. Input frames keep reaching the VAD _while_ TTS streams, so speech during a reply closes the synthesis generator and truncates the output at the sample the user spoke over.

A live session (`src/voice/session.py`) is that loop run repeatedly over one continuous source, with the WAV at each end replaced by a device. The frames are the same frames either way, which is why the whole thing stays testable without hardware: a list of frames and a recording stand-in for the speaker prove the same code path a microphone drives.

## Run one turn

```sh
uv sync --group live        # ~1.7 GB of wheels with stt (CPU torch); weights follow on first use
uv run python -m voice question.wav answer.wav --gateway http://127.0.0.1:8000
```

`live` is a non-default dependency group, so a plain `uv sync` — and the gate — install none of it. It pulls in GPL components (phonemizer-fork, GPL-3.0-or-later; espeak-ng through espeakng-loader, GPL-3.0) from PyPI onto your machine; they are not shipped in this repository, and a redistributed bundle that includes them would fall under the GPL (see `NOTICE`).

`stt` is the smaller half: faster-whisper alone, about 420 MB rather than 1.7 GB, for a caller that wants `--transcribe` and nothing else. That is what surface's dock microphone spawns, so a box that only listens does not have to carry a synthesizer. Both groups go into the same environment:

```sh
UV_PROJECT_ENVIRONMENT=.venv-live uv sync --group live --group stt
```

`.venv-live` rather than `.venv`, because `uv sync` prunes whatever the groups it was given do not name — a gate run against the default environment would quietly uninstall the engines from under a working microphone.

In Pronis this environment is optional: the cockpit's setup card offers it as the Voice companion, which runs the sync above, and `install.sh` keeps it current only on a box that has it or ticked it.

Input is 16-bit mono 16 kHz WAV. The engines are **not** runtime dependencies: every heavy import lives inside an `engines/*.load()`, so the package, its tests and the gate run on a machine that has none of them installed. CPU-only throughout — nothing here asks for a GPU.

Weights, all user-local, downloaded on first use: Silero VAD ships in its wheel (~2 MB), faster-whisper `distil-small.en` 321 MB to the HuggingFace cache, Kokoro-82M 313 MB. `scripts/fetch_models.py` fetches ahead of first use instead, 1.7 GB in one run: Parakeet 640 MB, `distil-small.en` 321 MB, and the three streaming candidates it measures but does not ship — sherpa-onnx Nemotron 632 MB, sherpa-onnx Zipformer 70 MB, Vosk 68 MB into `~/.cache/vosk`.

Every size on this page is `du -sh` on a real install, measured 2026-09-16: 31 MB for a plain `uv sync`, 420 MB with `stt`. `live` with `stt` is 1.7 GB since torch and torchaudio come from PyTorch's CPU index (`[tool.uv.sources]`, measured on a fresh environment 2026-11-20); with PyPI's CUDA build it was 6.1 GB, for a GPU nothing in `live` uses. An environment synced before that change keeps the CUDA wheels it has (`--inexact`); deleting `.venv-live` and syncing again frees them.

## Run a live session

The other mode is the only one that opens audio hardware. It holds the microphone, answers turn after turn, plays each reply as it is generated, and shows the transcript growing while you speak.

```sh
uv run python -m voice --live --gateway http://127.0.0.1:8000
```

It needs three things the file mode does not: the `live` group installed, a chat gateway actually answering, and a working microphone and speaker. `--turns 1` stops after one exchange, which is the honest first run; `--latency-ms` is the buffer knob, and the thing to raise first if playback breaks up.

**This has never been run.** Everything under it is covered by tests against stand-ins, and the two device commands were checked against `parec --help` and `pacat --help` on the development box — but opening a microphone is not something a test suite may do on someone's machine, so the first real session is the owner's. Expect to tune `--latency-ms`, and expect the wake word to matter: `AlwaysAwake` is still the default, so a live session answers every voice it hears, including a television, unless `--wake "hey jarvis"` arms the spotter.

Audio goes in and out through `parec` and `pacat` (`src/voice/devices.py`), the PulseAudio compatibility tools PipeWire provides here — subprocesses rather than a binding, because this package declares no runtime dependencies and `--raw` hands over exactly the mono PCM16 the pipeline speaks.

## Transcribe one file

The third mode answers nothing and says nothing — it turns one recording into text and exits.

```sh
uv run python -m voice --transcribe question.wav
```

It exists because another process wants the words, not a conversation: the surface cockpit's microphone button captures 16 kHz mono PCM in the browser and its gateway spawns this in voice's own venv, the way every sidecar is reached — over a process boundary, never by importing across repos. Only the speech engine is loaded, so no chat gateway has to be answering and Kokoro need not even be installed.

The transcript goes to stdout and nothing else does, so the caller can read the pipe as the answer. A recording nobody spoke into prints an empty line and exits 0, which is a true answer and not a failure; a file that is missing, is not a WAV, is not 16-bit, or is not 16 kHz exits non-zero with one line on stderr. Converting a rate or a width is deliberately not this mode's job — a caller that resamples wrong would get plausible nonsense back rather than an error.

## Stream partial transcripts

`--transcribe`'s live sibling, for a caller that has no file to point at because the recording is still happening — a push-to-talk button that wants to show words on screen while the person is still talking, rather than wait for them to let go.

```sh
python -m voice --stream
```

There is no input path: raw PCM16 mono 16 kHz arrives on stdin as it is captured, and EOF is what ends the utterance. Every event is one JSON object on its own line, flushed as it is produced — `{"ready": true}` once the streaming decoder is loaded and before any audio is read, `{"partial": "…"}` each time the hypothesis grows, and exactly one `{"final": "…"}` at EOF. The engine is the same sherpa-onnx decoder `--live`'s transcript strip already streams through, so it carries the same limits: read `docs/LIVE-TRANSCRIPT.md` before building a caller against it.

## Speak a reply

The fourth mode is the reply half of `--transcribe`: text in, the box's own voice out through its speaker. It exists for the same caller — the surface gateway, which has a finished reply and no way to say it, because a browser page cannot reach the box's audio output and the synthesizer lives in this venv.

```sh
python -m voice --speak
```

There is no input path here either. One JSON object per line arrives on stdin: `{"text": "…"}` says something, `{"stop": true}` cuts off whatever is being said right now. Back on stdout, one object per line: `{"ready": true}` once Kokoro is loaded and before anything is read, then `{"spoke": "…"}` for a reply that was heard to the end and `{"stopped": "…"}` for one that was interrupted. A caller may send the next line before the last is heard: a line with another already waiting is not drained, so the next is synthesized while this one still plays, and its `spoke` means handed to the player. A stop cuts the line playing and every line queued behind it, each answered `stopped`.

The process is long-lived on purpose. Loading the synthesizer takes seconds, and a caller that spawned one per reply would pay that every turn, so a barge-in is a message rather than a kill — and `SIGTERM` still stops the audio rather than orphaning a player that keeps talking after the process is gone.

## Wake word

`WakeWord` (`src/voice/interfaces.py`) is the gate in front of the VAD: frames before the wake phrase never reach it. Two implementations: `AlwaysAwake` (`src/voice/wake.py`), for push-to-talk and the default of `--live`, and `SherpaWakeWord` (`src/voice/engines/sherpa_kws.py`), sherpa-onnx's open-vocabulary keyword spotter. The spotter is a 3.3M-parameter streaming recogniser that may only output the phrases it is given, so the phrase is text, not a trained model: `--wake "hey jarvis"` on `--live` or `--dictate`. Model and code are Apache-2.0; openWakeWord was the earlier plan and was set aside because its pre-trained phrase models are CC-BY-NC-SA (pronis `DECISIONS.md` D.3).

The model (~20 MB) downloads on first use from the k2-fsa release into `~/.cache/pronis/voice/` (a box that has not run setup keeps using `~/.cache/hai-voice/`). `sentencepiece` (live group) turns the phrase into the model's word pieces at load.

Measured 2026-11-14 with Kokoro voices on a noise floor, not a microphone: 91% of "hey jarvis" utterances fire, 0 of 120 near-misses do ("hey Travis", "Jarvis Cocker"), at about 3% of one core. A miss depends on where the phrase falls against the model's audio chunks, so saying it again works. `scripts/live_wake_check.py` reruns that measurement for any phrase or threshold. A real room sets the threshold: raise `--wake-threshold` (default 0.1) on false wakes, lower it on misses.

### Dictate: the wake word, then a transcript

```sh
UV_PROJECT_ENVIRONMENT=.venv-live uv run python -m voice --dictate
```

Holds the microphone, waits for "hey jarvis" (`--wake` changes it), says `awake — speak` on stderr when the phrase fires, transcribes the one utterance that follows with faster-whisper and prints `{"heard": "..."}` on stdout, then waits again. The first line is `{"ready": true}`. No gateway and no TTS are loaded. `--turns N` stops after N utterances.

**Leave a beat after "hey jarvis".** The spotter fires 0.35 to 0.9 s after the phrase ends, later when speech runs straight on, and nothing heard before it fires reaches the transcript. With a short pause every test utterance came through whole; spoken straight on ("hey jarvis, what time is it"), 2 of 4 test voices lost the first word or two (measured 2026-11-14, Kokoro). Locating the phrase's end from sherpa's keyword timestamps was tried and dropped: on a long stream they count from an origin sherpa moves itself.

### Always on: the box's wake word

```sh
UV_PROJECT_ENVIRONMENT=.venv-live uv run python -m voice --wake-service
```

What `pronis-wake.service` runs (the unit is `units/pronis-wake.service` here; this repo's `addon.toml` makes it the Pronis addon `voice`, off by default, needing the Voice companion and switched on in the Marketplace; a box that already had the Voice companion keeps it on), so "hey jarvis" works whether or not any page is open. It is `--dictate` with two differences: the utterance goes to surface as a spoken question (`voice` frames ending in `ask: true`, which the gateway transcribes and asks in the live talk, then speaks the reply), and it follows the owner's "hey jarvis" setting in the cockpit, whose seconds of quiet end a question; off closes the microphone. The phrase is that setting's `wake_phrase` key (the cockpit's pen writes it; `--wake` overrides it, absent means "hey jarvis"), and a change rebuilds the spotter at the next look at the file, with no restart. Nobody speaking for those seconds after the phrase ends the wake, so a false wake does not turn the next voice in the room into a question.

It records from the first hardware microphone that is not a Bluetooth headset (`devices.pick_source`), the laptop's own before a USB one; a virtual node (EasyEffects, a noise filter, a combined sink) is skipped, since it records or plays through whatever it follows, a headset included. A recording on a headset's mic makes WirePlumber switch the headset from A2DP to HFP, and whatever plays through it pauses; a stream pinned to another source never triggers that, and calls keep the switch. `--source <node.name>` (`pactl list sources short`) names another device, a headset included.

That microphone is recorded through WebRTC's noise suppression, gain control and echo cancellation (`devices.CleanedSource`: a private `pipewire -c` process publishing `pronis_wake_clean`, gone when the service stops), the processing the cockpit's own spotter got from the browser. Raw, the laptop's mic was too noisy for the spotter: measured 2026-11-19 on omarchy, the floor fell from RMS 329 to 33 cleaned, and a synthetic "hey jarvis" at mic level on that floor fired 9 times in 24 against 3 raw. The echo reference is the monitor of the first hardware output that is not Bluetooth (`devices.pick_reference`), pinned like the mic, so the box's own voice through its speakers is taken out and no new output appears. Never the default output: a monitor keeps its output running, so on a headset it held an A2DP stream of silence open, and a multipoint headset then stopped whatever the owner's phone played through it (2026-11-23, omarchy). With no such output the raw mic is recorded. When the cleaner cannot start, the raw mic is recorded and the log says so. The log also names each phrase heard and each wake nobody spoke after: a "hey jarvis" with neither line was never heard.

`scripts/wake_service_check.py` runs the real spotter and VAD over Kokoro's "Hey Jarvis." plus a request in four voices, against a stub gateway. Measured 2026-11-19 on omarchy: each voice asked once, with the request and its quiet as the audio; "Hey Travis." asked nothing. At exactly 1.0 s of lead-in two voices miss the phrase, the spotter's known blind spot.

### In a web page: `web/`

The same spotter runs in a browser, so a page (the cockpit, the guest app on a desktop, an Android phone or a phone's browser) hears "hey jarvis" on the device itself, with no Python and no audio leaving the device before the phrase (pronis `DECISIONS.md` D.135). `web/` holds sherpa-onnx's keyword spotter built to WebAssembly with the same gigaspeech model baked in and the same score and threshold (`tests/test_web.py` holds them equal) (`sherpa-onnx-wasm-kws-main.{js,wasm,data}`, about 18 MB that each device downloads once), the worker that runs it (`wake-worker.js`) and `wake.js`, the module a page imports:

```js
import { createWake } from "./wake/wake.js";
const wake = createWake({
  onWake: () => mic.toggle(), // return false to ignore this wake
  onQuiet: () => mic.toggle(), // the person has been quiet for the set seconds
  report: (state, detail) => {}, // off | loading | armed | awake | error
});
wake.setQuiet(4);
await wake.arm(); // opens the microphone; disarm() closes it
```

After a wake, `wake.js` measures quiet with an energy gate: three times the room's noise floor, learned while armed. `release()` goes back to listening without waiting for the quiet (call it when the person ends the recording by hand).

The built files are committed, so nothing builds on a box. `web/build.sh` rebuilds them from a pinned sherpa-onnx commit (about 20 minutes, 2 GB under `~/.cache/pronis/voice/build`); only needed to change the model or sherpa-onnx.

`web/check.py` checks a change end to end in headless Chrome whose fake microphone plays Kokoro saying "Hey Jarvis.", a beat, then a request, in four voices, and a clip of near-misses:

```sh
UV_PROJECT_ENVIRONMENT=.venv-live .venv-live/bin/python web/check.py --quiet 4
```

Measured 2026-11-14 on this laptop (headless Chrome, fake microphone): 3 of 4 voices woke once (bf_emma missed), release came 0.5 to 0.7 s before the expected time (the last word plus 4 s; Kokoro's trailing silence counts as speech in that figure), 0 of 4 near-misses woke, armed 1.2 s after the page asked for the microphone.

## Why no Pipecat (yet)

The Blueprint offers Pipecat or the lighter RealtimeSTT/RealtimeTTS. Neither earns its weight at this transport: RealtimeSTT/RealtimeTTS own the microphone and speaker by design, which is exactly the hardware these tests must not need — `--live` has devices now, but they are two optional seams a test replaces with a list and a recorder, not a framework the pipeline is built inside — and Pipecat's interruption lives in its async frame pipeline plus a device or WebRTC transport — a large dependency tree and an event loop bought for one rule (_VAD speech-start cancels TTS_) that is twenty lines here. What is reused is the part that matters: the engines themselves, each behind the thin seam in `interfaces.py`. Those seams are what a Pipecat `FrameProcessor` would wrap when a real-time transport arrives, so the option stays open rather than being foreclosed.

## Live transcript and barge-in

The turn loop can show what it is hearing while you speak, and keep the words you say when you talk over an answer. It is off by default: pass `build_pipeline(live_transcript=True)`, which adds a second, streaming speech engine (Nemotron Speech Streaming 0.6B over sherpa-onnx, CPU) alongside the batch one that still produces the transcript a turn is answered from. `--live` turns it on for you.

A partial is only worth something while it is still being spoken, and `run_turn` does not return until the turn is over — so anything that wants to show or publish one is told during the turn, by `session.announce_partials(pipeline, callback)`. That decorates the streaming decoder rather than adding a pipeline parameter, because the seam the pipeline already talks to is the exact point every partial passes through, `finish()`'s tail included.

Read `docs/LIVE-TRANSCRIPT.md` before building anything on it. Several of its limits look like bugs in the consumer rather than known behaviour of the engine — the live text arrives upper case and unpunctuated where the final text does not, it can rewrite an earlier word rather than only growing, and the accuracy figures in `docs/STREAMING-OPTIONS.md` are measured against a synthetic voice and are not a word error rate.

## Batch voice-note transcription

`scripts/transcribe_queue.py` walks a texting vault (texting `FORMAT.md`), finds every `![[Attachments/…]]` embed that points at audio and has no transcript under it, transcribes it, and writes the transcript back as the `> *transcript: …*` line that row of the field mapping specifies. That line is also the resume marker: an embed that already has one is never sent to the model again, so the job survives being killed mid-run — which is what lets it be idle-triggered.

```sh
uv pip install "onnx-asr[cpu,hub]" soundfile   # 640 MB of weights on first use
python scripts/transcribe_queue.py --vault ~/texting-vault --dry-run
```

The model is **NVIDIA Parakeet TDT 0.6B v3**, ONNX INT8 through `onnx-asr` (numpy + onnxruntime, no NeMo toolkit). It is the batch engine rather than V1's faster-whisper because it needs no CUDA/cuDNN on the loader path, runs several times faster on CPU and is a third the size, at slightly better English WER. It is _not_ WhisperX: diarization and alignment answer a multi-speaker meeting, and a voice note has one speaker.

**Honesty about coverage.** Parakeet v3 knows 25 European languages, not Whisper's 99, and auto-detects rather than taking a hint — so audio outside that set comes back as fluent-looking nonsense. The adapter therefore always runs `with_timestamps()` and turns the decoder's own token log-probabilities into a mean per-token probability. Below `--min-confidence` (0.65 by default, a starting point to calibrate on the first real run, not a measured constant) the line is written flagged:

```
> *transcript (low confidence 0.21, may be mistranscribed): kolla ni to nasu*
```

`onnx-asr` reads PCM WAV itself; `.opus`/`.ogg`/`.flac` go through `soundfile` if it is installed. A container neither can decode (`.m4a`, `.aac`) is reported as failed and left with no marker, so it is retried once a decoder exists — never marked done.

### As a background job

pronis `background/`'s BG3 manifest registers it as `voice-transcribe`. BG3 has not landed yet, so this is the entry it will carry — BG3 subprocess-invokes the script inside this repo's venv and never imports it, which is what keeps onnx-asr and onnxruntime out of `background/`'s stdlib-only environment:

```toml
[jobs.voice-transcribe]
repo = "voice"
entrypoint = "scripts/transcribe_queue.py"
trigger = "idle"
gates = ["afk", "battery", "soft-budget"]
```

The vault path comes from `--vault` or `$PRONIS_TEXTING_VAULT`.

### Runbook — the first run over real voice notes

Everything above was built and tested on synthetic fixtures. Real voice notes are the owner's to run, by hand, in this order:

1. `python scripts/transcribe_queue.py --vault <vault> --dry-run` — the counts only; nothing is written.
2. Copy one conversation note plus its attachments to a scratch vault and run for real there. Read the transcripts against the audio.
3. Adjust `--min-confidence` until the flagged set matches what you would flag by hand, then put that number in the manifest entry.
4. Run over the whole vault. It is resumable, so ^C is free.
5. Only then let BG3 schedule it.

## Serve transcription on the GPU

A fourth way to turn a recording into text: a small HTTP worker that keeps faster-whisper on the CUDA card and answers the OpenAI transcription form, for a caller (context) that has a voice note and wants the words back fast.

```sh
uv sync --group gpu                  # faster-whisper + the CUDA 12 cuDNN/cuBLAS wheels, ~1.8 GB
.venv/bin/pronis-whisper serve-transcribe   # or: uv run python -m voice serve-transcribe
curl -F file=@note.wav -F language=fr http://127.0.0.1:18715/v1/audio/transcriptions
```

`GET /health` answers `{"ok": true}`. `POST /v1/audio/transcriptions/warm` (JSON `{"model"}`, or an empty body for the default) loads the model and runs it once over silence, then answers `{"model": "..."}`: a caller sends it when a microphone opens, so the first clip takes under a second instead of about seven (RTX 4050). `POST /v1/audio/transcriptions` takes a 16 kHz mono 16-bit WAV as `file` (the caller converts; 25 MB at most), an optional `language` (two or three lowercase letters) and `response_format=json`, and answers `{"text": "..."}`. Errors are `{"error": {"message", "type"}}` with 400, 413, 500, or 503 when the model cannot load (no CUDA, out of memory). One transcription runs at a time; a second waits.

The model is the form's `model` when it is `large-v3-turbo`, `large-v3` or `distil-large-v3`, otherwise `PRONIS_WHISPER_MODEL` (default `large-v3-turbo`, about 1.5 GB on the card, int8_float16, VAD on). It loads on the first request and only one stays resident. `PRONIS_WHISPER_PORT` (18715) and `PRONIS_WHISPER_IDLE_S` (300) set the port, bound to 127.0.0.1, and how long the worker waits without a request before it exits 0 and frees the card to suspend; `machine/boot/units/pronis-whisper.socket` in pronis starts it again on the next connection.

The cuDNN and cuBLAS wheels are not on the loader path, so the worker re-executes itself once with their `site-packages/nvidia/*/lib` directories on `LD_LIBRARY_PATH`; without that the first model load dies with "Unable to load any of {libcudnn_ops.so.9...}". It is started through the `pronis-whisper` script so its command line carries that name.

Measured 2026-11-10, RTX 4050 6 GB: a 30 s French clip took 13.3 s on the first request (load plus CUDA start-up), 1.25 s on the second; 1,165 MiB on the card while resident, 0 after the idle exit.

## Tests

`uv run pytest`. Everything runs offline in-process: known fixture WAVs (`tests/fixtures/`, regenerated by `make_fixtures.py`) round-trip through the pipeline, barge-in is proved with scripted VAD event sequences, and each engine adapter is driven by a stand-in for the model it wraps. The batch job runs over a synthetic one-note vault built in a tmp dir from those same fixture WAVs — no real export, no real voice note, ever.
