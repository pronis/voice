# hai-voice — ARCHITECTURE

## What it owns

Two capabilities over one set of seams: the live turn (WAV in → VAD → STT → the core → streaming TTS → WAV out, stopping when spoken over) and batch transcription of voice notes over a texting vault.

Callers do their own work: this sidecar holds no server. It is a per-turn CLI against the gateway, plus a background job. The core is one chat-completions URL as far as it is concerned.

## Contract

- Spec: no Spec of its own — OpenAI `/v1/chat/completions` against the gateway. Blueprint slot 10.
- Port: none.
- Auth: whatever the gateway URL needs; the shared local token when that URL is a HAI port.

## How it enters OpenJarvis

Not as a plugin. Four ways in:

- One turn, file in, file out: `python -m pronis_voice in.wav out.wav`.
- Transcription alone: `python -m pronis_voice --transcribe in.wav` prints the text and exits, loading the speech engine and nothing else — no gateway, no TTS. This is what the hai-surface cockpit's microphone button spawns.
- A live session: `python -m pronis_voice --live` — the only mode that touches the microphone and the speaker. `--turns` stops after N; `--latency-ms` is the audio buffer, and the floor on how late an interruption is noticed.
- As the idle job `voice-transcribe` in `hai-os/background/jobs.toml`.

Nothing publishes off-process. A live session is a foreground process holding a device, not a port, and no event shape is committed to — `--live` has not been run against real hardware yet.

## Seams

| seam | direction | contract |
| --- | --- | --- |
| `interfaces.py` | internal | the seams the pipeline is assembled over — `VAD`, `Transcriber`, `StreamingTranscriber`, `FileTranscriber`, `Synthesizer`, `Speaker`. `assembly.py` wires either the real engines or stand-ins, so every test runs without a model. |
| `Speaker` | out | the seam that makes barge-in audible rather than test-only: it must not block, or the speaker and the microphone stop advancing together (`pipeline.py`). |
| partials | out | `session.announce_partials` decorates the `StreamingTranscriber` so partial text is observable during a turn, without the pipeline knowing who is watching. |
| engines | out | each adapter keeps its heavy import inside `load()`, so importing the package costs nothing. |
| microphone / speaker | in/out | `devices.py`, as PipeWire processes. |
| gateway | out | `gateway.py` — one chat-completions URL, nothing else known about the core. |
| texting vault | in/out | `transcribe_queue.py` walks it for voice notes and writes transcripts back. |

## Modules

| path | what it is |
| --- | --- |
| `src/pronis_voice/pipeline.py` | the turn loop: listen, transcribe, ask the core, speak — stop when spoken over |
| `src/pronis_voice/session.py` | `run_session` — turns back to back over one continuous frame source; `announce_partials` makes partials observable |
| `src/pronis_voice/interfaces.py` | the seams the pipeline is assembled over |
| `src/pronis_voice/assembly.py` | one call wiring the real engines, one wiring stand-ins |
| `src/pronis_voice/gateway.py` | the core, as one chat-completions URL |
| `src/pronis_voice/devices.py` | `Microphone` (`parec`) and `PipeWireSpeaker` (`pacat`) as subprocesses — mono PCM16, no WAV header, one `pacat` per stretch of uninterrupted speech |
| `src/pronis_voice/audio.py` | mono PCM16 helpers |
| `src/pronis_voice/wake.py` | `AlwaysAwake` (push-to-talk, `--live`'s default) and a scripted stand-in |
| `src/pronis_voice/transcribe_queue.py` | batch voice-note transcription over a texting vault |
| `src/pronis_voice/engines/whisper.py` | faster-whisper behind `Transcriber`, CPU int8 by default |
| `src/pronis_voice/engines/parakeet.py` | Parakeet TDT 0.6B v3 behind `FileTranscriber`, ONNX INT8 on CPU |
| `src/pronis_voice/engines/sherpa_onnx.py` | Nemotron Speech Streaming 0.6B behind `StreamingTranscriber`, over sherpa-onnx |
| `src/pronis_voice/engines/sherpa_kws.py` | sherpa-onnx open-vocabulary keyword spotter behind `WakeWord`; the phrase is text, the model downloads to `~/.cache/hai-voice/` |
| `src/pronis_voice/engines/silero.py` | Silero VAD behind `VAD` |
| `src/pronis_voice/engines/kokoro.py` | Kokoro behind `Synthesizer` |
| `scripts/fetch_models.py` | pulls the weights; nothing downloads at import time |
| `scripts/live_wake_check.py` | wake-word recall and false wakes on Kokoro speech, over lead-in offsets |

## Gate

`./.conductor-check` — `uv sync --locked`, `ruff check .`, `pytest tests`, then a dirty-tree check. Closes with `OK: ruff pytest`. Tests run against stand-ins, so the suite passes with no weights on disk and no GPU.

The real engines are the `live` dependency group, opted into with `uv sync --group live`. The gate runs `uv sync --all-extras`, which does not touch a non-default group — so a green gate does not mean a live session works.

## What breaks it

- A heavy import escaping a `load()`: importing the package then costs seconds and a model download.
- An engine `build_pipeline` imports that no install line provides. This happened: silero-vad, torch and kokoro were undeclared until 2026-09-08, so both CLI modes imported three packages nothing would have installed.
- A `Speaker` implementation that blocks: barge-in stops working, silently.
- Weights absent where a real engine is wired instead of a stand-in.
- The gateway URL moving, or requiring auth the CLI does not send.
- PipeWire absent or the device names changing under `devices.py`.
- The k2-fsa release URL for the keyword model moving: the first `--wake` or `--dictate` on a fresh box then fails at load.

## Decisions

`BATCH.md` — the batch reports; the wake-word licence and "one STT engine or two" were both open on review day. `docs/STREAMING-OPTIONS.md`, `docs/LIVE-TRANSCRIPT.md` — the streaming calls, including why not Pipecat yet.
