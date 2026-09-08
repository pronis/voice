# Batch report — hai-voice

Append-only. One section per batch, written by the batch's closing task after it has
re-run every observable the batch claimed.

## Batch 10+13 — voice turn (V1) and batch transcription (V2), 2026-09-04

### Gate

`./.conductor-check` closes with `OK: ruff pytest` — `uv sync --locked`, `ruff check .`
clean, `43 passed in 0.05s`, tree clean afterwards. (Inside a task sandbox the gate needs
`UV_CACHE_DIR` pointed somewhere writable; the unsandboxed runner uses the default cache.)

### What landed

| Commit | What |
| --- | --- |
| `9dfc977` | Blueprint slot 10 voice turn: WAV → wake word → VAD → STT → gateway → streaming TTS → WAV, barge-in in the turn loop. Engines (Silero, faster-whisper, Kokoro) behind `interfaces.py` seams and lazily imported, so package, tests and gate run with none installed. |
| `141c434` | PROGRESS trail for V1. |
| `2a1ed82` | V2: `scripts/transcribe_queue.py` + `engines/parakeet.py` (Parakeet TDT 0.6B v3, ONNX INT8 via `onnx-asr`) behind the `FileTranscriber` seam. The `> *transcript: …*` line written back into a texting note doubles as the resume marker; a transcript under `--min-confidence` is written flagged. |
| `dcaf9a4` | PROGRESS trail for V2. |
| this commit | This report. No code changed — everything below re-ran green as found. |

### Observables, re-run after every later commit

- **V1 — "29 offline tests including scripted barge-in": holds.**
  `pytest tests/test_pipeline.py tests/test_barge_in.py tests/test_gateway.py
  tests/test_audio.py tests/test_engines.py` → `32 passed in 0.05s`; three of those 32
  are the Parakeet adapter tests V2 added to `test_engines.py`, so V1's own set is 29.
- **V2 — "14 new offline tests over a synthetic vault": holds.**
  `pytest tests/test_transcribe_queue.py` → `11 passed in 0.02s`, plus the three
  Parakeet tests above = 14.
- **Both together: holds.** `pytest -q tests` → `43 passed in 0.05s`.

### Integration across the two tasks

- **V1, file in → file out on a synthetic clip.** `tests/fixtures/utterance.wav`
  (22 400 samples @ 16 kHz = 1.400 s) through `build_fake_pipeline` with an RMS
  energy VAD reading the clip itself: transcript `'hello'`, reply `'You said: hello'`,
  24 044-byte reply WAV of 12 000 samples = 0.750 s. Turn 0.84 ms, write 0.05 ms,
  total 0.90 ms — 0.0006× realtime with scripted engines, i.e. the wiring costs
  nothing and the whole turn budget belongs to the models.
  Same run on `barge_in.wav` (2.000 s, two bursts): `interrupted=True`, reply
  truncated to 9 536 samples = 0.596 s at the sample the second burst starts.
  Barge-in therefore holds against real audio, not only against scripted VAD events.
- **V2, fixture WAV → transcript line written back.** `scripts/transcribe_queue.py`
  driven through its real `__main__` over a tmp-dir vault holding one note and
  `Attachments/voice-note.wav` (the V1 fixture). Pass 1: `1 transcribed (0 flagged
  low-confidence), 0 already done, 0 missing, 0 failed`, rc=0, 13.1 ms, and the note
  gains `> *transcript: synthetic voice note of 1.4 seconds*` directly under its embed.
  Pass 2 over the same vault: `0 transcribed …, 1 already done`, rc=0, 0.5 ms, file
  unchanged — the resume marker holds, which is what makes the job killable.
  Only the neural net was stood in for (a fake `onnx_asr` module); `LazyParakeet →
  parakeet.load → ParakeetTranscriber → confidence_of → transcript_line → write-back`
  is the real path, and the fixture WAV is really read off disk.

### What stays unverified, and why

- **No real model has ever run in this repo.** faster-whisper, Kokoro, Silero and
  Parakeet are all exercised against stand-ins. The weights are downloadable
  (Parakeet ~670 MB, Kokoro ~330 MB) but a task sandbox has neither the network
  allowance nor the minutes, and the gate must stay seconds. First real decode is
  the owner's, from the README runbook.
- **`--min-confidence 0.65` is a guess, not a measurement.** Nothing in the tests can
  calibrate it; step 3 of the runbook is what sets it.
- **No audio hardware has been touched.** WAV is the transport at both ends by
  design; microphone and speaker paths do not exist yet.
  - Superseded 2026-09-08: they exist now (`src/hai_voice/devices.py`,
    `python -m hai_voice --live`) and WAV is still the transport for everything
    else. But the claim survives where it counts — no device has been *opened*.
    Opening one is not something a test suite may do on a developer's machine, so
    the adapters are thin, the decisions above them are covered, and the first
    real session is the owner's. Read that section of README.md before trusting
    the live path.
- **The gateway has never answered.** `GatewayChatClient` is tested through an
  injected `urlopen`; no surface gateway was running on `:18700` to talk to.
- **Wake word is a stub.** `AlwaysAwake` is what the pipeline ships with;
  openWakeWord's pre-trained weights are CC-BY-NC-SA, so shipping them is a licence
  decision, not a coding one.
- **`.m4a`/`.aac` voice notes cannot be decoded** unless `soundfile` grows a reader —
  they are reported failed and left unmarked, so they retry later rather than
  recording as done.

### What later batches may rely on

- `hai_voice.interfaces` is the stable surface: `VAD`, `WakeWord`, `Transcriber`,
  `FileTranscriber`/`Transcript`, `ChatClient`, `Synthesizer`, `AudioChunk`,
  `VadEvent`. Anything with those methods drops in; nothing in the pipeline imports
  an engine.
- `python -m hai_voice in.wav out.wav [--gateway URL] [--model NAME]` is the one-turn
  entry point, and `build_fake_pipeline(vad)` is the no-dependency assembly a caller
  can test against.
- `scripts/transcribe_queue.py --vault <dir> [--dry-run] [--min-confidence F]
  [--model NAME]` is BG3's `voice-transcribe` entrypoint: subprocess-invoked by path,
  never imported, so onnx-asr stays out of `background/`'s stdlib-only environment.
  Exit 1 means at least one file failed. The README carries the manifest entry BG3
  should register.
- The write-back format is hai-texting `FORMAT.md`'s `> *transcript: …*` row, indented
  to match the embed line. A texting-side reader can treat its presence as "done".
- Chat goes to the surface gateway's `/v1/chat/completions` at `:18700`
  (`gateway.DEFAULT_BASE_URL`); nothing else in the sidecar opens a socket.

### Decisions only the owner can take

1. **Wake word.** Ship openWakeWord's CC-BY-NC-SA weights, train a "hey jarvis" model
   from scratch, or stay always-awake behind push-to-talk. Nothing depends on the
   answer yet, so it is cheap to defer — but it is a licence call, not a technical one.
2. **The first real run.** Both capabilities are unproven against real audio until the
   runbook is run by hand; the texting privacy rule puts that in his hands alone.
   `--min-confidence` gets its real value there.
3. **Two STT engines in one sidecar.** V1 uses faster-whisper, V2 Parakeet, for the
   stated reason (faster-whisper wants CUDA/cuDNN on the loader path even CPU-only).
   Consolidating on Parakeet for both — and accepting its 25 languages instead of
   Whisper's 99 — would remove a dependency and a concept, and is the kind of call
   the "simplicity at the owner's surface" rule wants made deliberately.
4. **Whether the voice turn ever needs a real-time transport.** The current design is
   file-at-both-ends and deliberately not Pipecat/RealtimeSTT. A live mic turn means
   adopting one of those behind the same seams, which is a dependency decision.
