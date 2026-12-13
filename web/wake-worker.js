/* wake-worker.js — the keyword spotter, off the page's main thread.

   sherpa-onnx's open-vocabulary spotter (D.3, D.135 of the composition), built to
   WebAssembly by build.sh with the gigaspeech 3.3M int8 model baked into the
   .data file. The page (wake.js) posts audio blocks at whatever rate its
   AudioContext runs (sherpa resamples to 16 kHz itself) and hears back one
   message per hit.

   In:  {type: "config", keywords, score, threshold}   once, first
        {type: "audio", rate, samples: Float32Array}
        {type: "reset"}                                 a fresh stream
   Out: {type: "ready"} | {type: "wake"} | {type: "error", message} */

let config = null;
let kws = null;
let stream = null;

function fail(message) {
  self.postMessage({ type: "error", message: String(message) });
}

function start() {
  if (!config || !self.Module.calledRun || kws) return;
  try {
    const bytes = new TextEncoder().encode(config.keywords).length;
    kws = createKws(self.Module, {
      featConfig: { samplingRate: 16000, featureDim: 80 },
      modelConfig: {
        transducer: {
          encoder: "./encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
          decoder: "./decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
          joiner: "./joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
        },
        tokens: "./tokens.txt",
        provider: "cpu",
        modelType: "",
        numThreads: 1,
        debug: 0,
        modelingUnit: "",
        bpeVocab: "",
      },
      maxActivePaths: 4,
      numTrailingBlanks: 1,
      keywordsScore: config.score,
      keywordsThreshold: config.threshold,
      keywords: "",
      keywordsBuf: config.keywords,
      keywordsBufSize: bytes,
    });
    if (!kws.handle) throw new Error("the spotter refused its configuration");
    stream = kws.createStream();
    self.postMessage({ type: "ready" });
  } catch (err) {
    fail(err && err.message ? err.message : err);
  }
}

self.Module = {
  onRuntimeInitialized: start,
  onAbort: (what) => fail(`spotter stopped: ${what}`),
  print: () => {},
  printErr: () => {},
};

self.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "config") {
    config = msg;
    start();
  } else if (msg.type === "reset") {
    if (stream) { stream.free(); stream = kws.createStream(); }
  } else if (msg.type === "audio" && stream) {
    stream.acceptWaveform(msg.rate, msg.samples);
    while (kws.isReady(stream)) {
      kws.decode(stream);
      if (kws.getResult(stream).keyword) {
        // reset is what stops sherpa reporting the same hit on the next decode
        kws.reset(stream);
        self.postMessage({ type: "wake" });
      }
    }
  }
};

try {
  importScripts("sherpa-onnx-kws.js", "sherpa-onnx-wasm-kws-main.js");
} catch (err) {
  fail(`could not load the spotter: ${err.message}`);
}
