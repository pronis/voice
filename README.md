# hai-voice

HAI OS voice, two capabilities over one set of engine seams:

1. **The live turn** — VAD → STT → core → streaming TTS with barge-in, file-transport
   testable (no audio hardware needed for tests). Blueprint slot 10; the core is just
   the chat-completions URL it talks to.
2. **Batch voice-note transcription** — an idle-time background job that fills in the
   transcripts of a texting vault's voice notes.

Both are CPU-first.

Part of HAI OS — OpenJarvis (fork: EvolveJarvis) is the core; this is a sidecar. Build-week rules: `hai-os/RULES.md`.

## The turn

```
WAV in ──▶ wake word ──▶ Silero VAD ──▶ faster-whisper ──▶ /v1/chat/completions ──▶ Kokoro ──▶ WAV out
                              ▲                                                       │
                              └──────── speech here cancels synthesis ────────────────┘
```

`VoicePipeline.run_turn(frames)` (`src/hai_voice/pipeline.py`) is the loop. Input
frames keep reaching the VAD *while* TTS streams, so speech during a reply closes
the synthesis generator and truncates the output at the sample the user spoke over.

## Run one turn

```sh
uv sync
uv pip install silero-vad faster-whisper kokoro soundfile   # ~2 GB of weights on first use
uv run python -m hai_voice question.wav answer.wav --gateway http://127.0.0.1:8000
```

Input is 16-bit mono 16 kHz WAV. The engines are **not** runtime dependencies: every
heavy import lives inside an `engines/*.load()`, so the package, its tests and the
gate run on a machine that has none of them installed. CPU-only throughout — nothing
here asks for a GPU.

Weights, all user-local, downloaded on first use: Silero VAD ships in its wheel
(~2 MB), faster-whisper `distil-small.en` ~500 MB to the HuggingFace cache, Kokoro-82M
~330 MB.

## Wake word

Stubbed behind `WakeWord` (`src/hai_voice/wake.py`); `AlwaysAwake` is the default and
covers push-to-talk. openWakeWord is the intended engine — **its pre-trained weights
are CC-BY-NC-SA** (non-commercial, share-alike), so shipping them is a licence
decision, while training a custom "hey jarvis" from scratch is not.

## Why no Pipecat (yet)

The Blueprint offers Pipecat or the lighter RealtimeSTT/RealtimeTTS. Neither earns
its weight at this transport: RealtimeSTT/RealtimeTTS own the microphone and speaker
by design, which is exactly the hardware these tests must not need, and Pipecat's
interruption lives in its async frame pipeline plus a device or WebRTC transport —
a large dependency tree and an event loop bought for one rule (*VAD speech-start
cancels TTS*) that is twenty lines here. What is reused is the part that matters:
the engines themselves, each behind the thin seam in `interfaces.py`. Those seams are
what a Pipecat `FrameProcessor` would wrap when a real-time transport arrives, so the
option stays open rather than being foreclosed.

## Live transcript and barge-in

The turn loop can show what it is hearing while you speak, and keep the words you
say when you talk over an answer. It is off by default: pass
`build_pipeline(live_transcript=True)`, which adds a second, streaming speech
engine (sherpa-onnx, CPU) alongside the batch one that still produces the
transcript a turn is answered from.

Read `docs/LIVE-TRANSCRIPT.md` before building anything on it. Several of its
limits look like bugs in the consumer rather than known behaviour of the engine —
the live text arrives upper case and unpunctuated where the final text does not,
it can rewrite an earlier word rather than only growing, and the accuracy figures
in `docs/STREAMING-OPTIONS.md` are measured against a synthetic voice and are not
a word error rate.

## Batch voice-note transcription

`scripts/transcribe_queue.py` walks a texting vault (hai-texting `FORMAT.md`), finds
every `![[Attachments/…]]` embed that points at audio and has no transcript under it,
transcribes it, and writes the transcript back as the `> *transcript: …*` line that
row of the field mapping specifies. That line is also the resume marker: an embed that
already has one is never sent to the model again, so the job survives being killed
mid-run — which is what lets it be idle-triggered.

```sh
uv pip install "onnx-asr[cpu,hub]" soundfile   # ~670 MB of weights on first use
python scripts/transcribe_queue.py --vault ~/texting-vault --dry-run
```

The model is **NVIDIA Parakeet TDT 0.6B v3**, ONNX INT8 through `onnx-asr` (numpy +
onnxruntime, no NeMo toolkit). It is the batch engine rather than V1's faster-whisper
because it needs no CUDA/cuDNN on the loader path, runs several times faster on CPU
and is a third the size, at slightly better English WER. It is *not* WhisperX:
diarization and alignment answer a multi-speaker meeting, and a voice note has one
speaker.

**Honesty about coverage.** Parakeet v3 knows 25 European languages, not Whisper's
99, and auto-detects rather than taking a hint — so audio outside that set comes back
as fluent-looking nonsense. The adapter therefore always runs `with_timestamps()` and
turns the decoder's own token log-probabilities into a mean per-token probability.
Below `--min-confidence` (0.65 by default, a starting point to calibrate on the first
real run, not a measured constant) the line is written flagged:

```
> *transcript (low confidence 0.21, may be mistranscribed): kolla ni to nasu*
```

`onnx-asr` reads PCM WAV itself; `.opus`/`.ogg`/`.flac` go through `soundfile` if it
is installed. A container neither can decode (`.m4a`, `.aac`) is reported as failed
and left with no marker, so it is retried once a decoder exists — never marked done.

### As a background job

hai-os `background/`'s BG3 manifest registers it as `voice-transcribe`. BG3 has not
landed yet, so this is the entry it will carry — BG3 subprocess-invokes the script
inside this repo's venv and never imports it, which is what keeps onnx-asr and
onnxruntime out of `background/`'s stdlib-only environment:

```toml
[jobs.voice-transcribe]
repo = "hai-voice"
entrypoint = "scripts/transcribe_queue.py"
trigger = "idle"
gates = ["afk", "battery", "soft-budget"]
```

The vault path comes from `--vault` or `$HAI_TEXTING_VAULT`.

### Runbook — the first run over real voice notes

Everything above was built and tested on synthetic fixtures. Real voice notes are the
owner's to run, by hand, in this order:

1. `python scripts/transcribe_queue.py --vault <vault> --dry-run` — the counts only;
   nothing is written.
2. Copy one conversation note plus its attachments to a scratch vault and run for
   real there. Read the transcripts against the audio.
3. Adjust `--min-confidence` until the flagged set matches what you would flag by
   hand, then put that number in the manifest entry.
4. Run over the whole vault. It is resumable, so ^C is free.
5. Only then let BG3 schedule it.

## Tests

`uv run pytest`. Everything runs offline in-process: known fixture WAVs
(`tests/fixtures/`, regenerated by `make_fixtures.py`) round-trip through the
pipeline, barge-in is proved with scripted VAD event sequences, and each engine
adapter is driven by a stand-in for the model it wraps. The batch job runs over a
synthetic one-note vault built in a tmp dir from those same fixture WAVs — no real
export, no real voice note, ever.
