# Live partial transcript and barge-in: options and their cost

This is a decision document, not a plan. It lays out the ways hai-voice could
show a live partial transcript (seeing what the system hears as you speak) and
get real barge-in (interrupting the assistant mid-response, including
capturing what you said while interrupting), what each one costs, and what
changes in this codebase to adopt it. Nothing here has been implemented, and
this document does not recommend a default configuration — it ends with one
opinion and its dissent, for the owner to weigh.

## Where the code stands today

Two files carry the whole turn loop:

- `src/hai_voice/interfaces.py` defines `Transcriber` as a single method,
  `transcribe(samples, rate) -> str`. It takes a complete utterance and
  returns a complete string. There is no partial-result shape at all — the
  protocol cannot express "here is what I have so far."
- `src/hai_voice/pipeline.py`'s `VoicePipeline._listen` (lines 67–85)
  accumulates incoming frames into one buffer from `VadEvent.SPEECH_START` to
  `VadEvent.SPEECH_END`, and only afterward does `run_turn` (line 62) call
  `self.transcriber.transcribe(speech, self.rate)` — once, on the whole
  utterance. Whatever engine sits behind `Transcriber`, hai-voice today calls
  it exactly once per turn, after the user has finished speaking.
- Interrupting the assistant mid-reply is *already implemented* and does not
  depend on ASR at all. `_speak` (lines 87–105) streams TTS chunks and calls
  `_monitor` (lines 107–120) between them; `_monitor` runs the same `VAD`
  instance over the frames arriving during playback, and the instant it sees
  `SPEECH_START` it returns the sample offset to truncate at, `_speak` closes
  the `Synthesizer` generator (`chunks.close()`, lines 101–104), and the turn
  is marked `interrupted`. Kokoro's generator shape makes this a `close()`
  call, per its adapter's own docstring (`src/hai_voice/engines/kokoro.py`).
  So "stop talking when spoken over" costs nothing further — it is proven by
  the existing test suite today (46 tests, `ScriptedTranscriber` and
  `ToneSynthesizer` stand in for the real engines).
- What's missing from that picture: `_monitor` consumes the frames it uses to
  detect the interruption (`next(stream, None)`, line 115) and throws them
  away — they are never appended to any buffer. The next call to `run_turn`
  resets the `VAD` (line 55) and calls `_listen` fresh, which waits for a new
  `SPEECH_START` on whatever frames are left in the stream. The words the user
  said in the act of interrupting — the ones that triggered `_monitor` to fire
  — are gone before `_listen` ever starts capturing. Today's barge-in stops
  the assistant instantly; it does not currently hear the sentence that
  interrupted it.

Every option below is measured against this baseline: barge-in's *stop*
half already exists and is free; a live partial transcript and a full
*hear-through-the-interruption* barge-in both require the same missing
piece — a transcriber that can be queried continuously, not once at the end.

## Two things that get conflated

**Live partial transcript** (seeing your words appear as you speak) and
**barge-in** (interrupting the assistant and having it actually register what
you said) are different features with a shared dependency, and it is easy to
price them as one thing.

- The *stopping* half of barge-in needs only what hai-voice already has: a VAD
  running continuously against the input stream, independent of whether TTS
  is playing. That's `_monitor`, today, unchanged.
- The *hearing* half of barge-in — capturing and transcribing what was said
  during the interruption, not just detecting that speech happened — needs an
  ASR engine that is running continuously against the input stream and can be
  queried for what it has heard, not one that is invoked once on a
  pre-buffered utterance. That is a genuine architecture change: `Transcriber`
  needs a streaming shape, and `_listen`/`_monitor` need to feed it
  continuously rather than handing it one batch of samples at SPEECH_END.
- Once that continuous, queryable ASR exists, a **live partial transcript is
  nearly free** — it is the same intermediate results the barge-in path
  already has to compute, surfaced to a UI instead of thrown away between
  queries.

So the cost in this document is almost entirely the cost of the *second* item
— an ASR engine that streams — not the first. Anything that gives you
continuous streaming ASR gives you both partials and full barge-in together;
anything that doesn't, at best gives you the "stop talking" behaviour hai-voice
already has.

## Option 1 — CPU streaming: sherpa-onnx (streaming Zipformer)

**What it does.** k2-fsa's sherpa-onnx runs streaming Zipformer transducer
models through ONNX Runtime, entirely on CPU, and emits real incremental
partial results as audio arrives — not a re-decode of a growing buffer, an
actually incremental online-transducer decode. Apache-2.0 licensed, CPU
execution confirmed, no network connection required.
[github.com/k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)

**Code changes.** `Transcriber` (`interfaces.py`) needs a streaming
counterpart — e.g. a new protocol with `accept_frame(frame) -> str | None`
returning the growing partial, alongside the existing batch `transcribe`. A
new `engines/sherpa_onnx.py` adapter wraps sherpa-onnx's streaming recognizer
behind that seam, following the existing pattern (`engines/silero.py` wraps
`VADIterator` the same way). `_listen` (`pipeline.py:67-85`) changes from
"accumulate silently, transcribe once at the end" to "feed every frame to the
streaming transcriber as it arrives, surface `Turn.partial_transcript` as it
updates." `_monitor` (`pipeline.py:107-120`) stops discarding the frames it
consumes — they get fed to the same streaming transcriber, so an interruption
carries a transcript instead of just a truncation point.

**Compute cost / LLM contention.** CPU-only, ONNX Runtime. Runs alongside a
GPU-resident local LLM with zero GPU contention — the two never compete for
the same device.

**License.** Apache-2.0.
[github.com/k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)

**Latency.** Measured here 2026-09-08 (see "Measured on this machine" below):
first partial 47ms on the 20M model and 54ms on the 70M, decoding 29x and 16x
faster than real time respectively on CPU alone. Both are an order of magnitude
faster than either batch engine this repo ships.

**What it does NOT give you.** English-only accuracy and vocabulary coverage
are weaker than Whisper/Parakeet's multilingual training in general, and the
measurement below puts a number on that gap: on the same three sentences where
both batch engines score 1.00, the 70M streaming Zipformer scores 0.67–0.91 and
the 20M one returns an empty string for one sentence entirely. Model size buys
back most of that — the 20M variant is not a usable candidate, the 70M one is —
at the cost of half the speed, which at 16x real time is a cost worth paying. It
also does not replace the batch
`FileTranscriber` used for voice-note transcription (`engines/parakeet.py`) —
this is a second, purpose-built live engine, not a swap-in upgrade for the
existing one.

## Option 2 — CPU streaming: Vosk

**What it does.** Kaldi-based, offline, streaming speech recognition; the
project's own doc states small models are around 50MB and support "continuous
large vocabulary transcription."
[github.com/alphacep/vosk-api](https://github.com/alphacep/vosk-api)

**Code changes.** Same shape as Option 1: a new streaming protocol next to
`Transcriber`, a new `engines/vosk.py` adapter, and the same `_listen`/
`_monitor` rewiring to feed frames continuously instead of batching.

**Compute cost / LLM contention.** CPU-only, and lighter than sherpa-onnx —
Vosk's small models are ~50MB versus multi-hundred-MB transducer checkpoints.
Zero GPU contention with the local LLM.

**License.** Apache-2.0.
[github.com/alphacep/vosk-api](https://github.com/alphacep/vosk-api)

**Latency.** Measured here 2026-09-08 (see "Measured on this machine" below):
first partial 270ms, decoding 3.5x faster than real time on CPU alone. Fast
enough to keep up with a speaker, but five times slower to first partial than
sherpa-onnx and roughly the same decode throughput as the batch engines already
in the repo — so the streaming shape, not raw speed, is what Vosk buys here.

**What it does NOT give you.** Vosk's small models trade accuracy for size;
they are noticeably behind Whisper/Parakeet-class models on WER, especially on
accented or noisy audio. Measured, that is 0.64–1.00 overlap against 1.00 for
both batch engines on the same three sentences — better than the 20M
sherpa-onnx model, worse than the 70M one on two of the three. This is the
cheapest option on the table and the one most likely to need a second look if
transcript quality (not just latency) turns out to matter for the partial
preview.

## Option 3 — GPU cache-aware NeMo streaming family

**What it does.** A separate, genuinely streaming family from NVIDIA's NeMo
toolkit — distinct from the batch Parakeet checkpoint already in this repo
(Option 4 covers that one). Three checkpoints, verified from their model
cards:

- `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi` — cache-aware
  FastConformer with four selectable latency profiles via `att_context_size`:
  0ms (`[70,0]`), 80ms (`[70,1]`), 480ms (`[70,16]`), 1040ms (`[70,33]`).
  CC-BY-4.0.
  [huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)
- `nvidia/parakeet_realtime_eou_120m-v1` — 120M params, p50 latency 160ms /
  p90 280ms, released under the NVIDIA Open Model License (not CC-BY).
  [huggingface.co/nvidia/parakeet_realtime_eou_120m-v1](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1)
- `nvidia/nemotron-3.5-asr-streaming-0.6b` (600M params) — 40 language-locales
  from one model, cache-aware FastConformer-RNNT, configurable chunk sizes of
  80/160/320/560/1120ms; NVIDIA describes the architecture as eliminating the
  "redundant overlapping computation" that buffered/chunked streaming (Option
  4, and Whisper wrappers, Option 5) pays for.
  [huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)

**Code changes.** Same shape as Options 1–2: a streaming protocol beside
`Transcriber`, a new `engines/` adapter (this one would need the NeMo runtime
or an ONNX export of it — heavier than the numpy+onnxruntime footprint of
`engines/parakeet.py`), and the same `_listen`/`_monitor` rewiring.

**Compute cost / LLM contention. This is the deciding fact for this option.**
These are cache-aware transformer-family models; their published latency
numbers are demonstrated on GPU, and nothing in any of the three model cards
above claims or measures real-time-factor performance on CPU. hai-voice's
constraint is that this machine already runs a local LLM on the one GPU it
has. Any of these checkpoints put a second model on that GPU, continuously,
for as long as the mic is open — not per-turn like the batch Parakeet job,
which runs idle-triggered and alone. That is scheduling contention with LLM
inference by construction, not by a bug that could be tuned away: two models
resident and both wanting the same device at conversational latency.

**License.** Two different licenses inside one family: CC-BY-4.0 for the
FastConformer-hybrid-streaming-multi checkpoint, the NVIDIA Open Model License
for `parakeet_realtime_eou_120m-v1` — read that license's terms before
shipping it in anything, it is not CC-BY. Nemotron-3.5's exact license was not
individually re-checked; NVIDIA's own summary describes it as open weights,
inspectable and fine-tunable without per-call billing.

**Latency.** See the comparison table; all three verified from their model
cards.

**What it does NOT give you.** Freedom from GPU contention — the entire point
of picking one of these over Options 1–2 is accuracy and multilingual
coverage at low latency, and that is a GPU workload, not a CPU one, contrary
to sherpa-onnx/Vosk which buy the opposite trade.

## Option 4 — Reuse Parakeet TDT (already a dependency) via buffered streaming

**What it does.** `engines/parakeet.py` already wraps `nemo-parakeet-tdt-0.6b-v3`
as a batch `FileTranscriber`. The temptation is to reuse that exact model for
live streaming instead of adding a new engine. Verified directly against an
NVIDIA engineer's own answer on the model's discussion board: TDT checkpoints
default to `greedy_batch` decoding for offline use, and "for streaming its
get changed to `greedy` for now" — a decoding-strategy downgrade for the
streaming path, which the same engineer characterizes as a necessary
operational change rather than free. The same reply confirms Option 3 exists
as a separate line: "We do also have dedicated cache-aware architecture for
streaming use cases."
[huggingface.co/nvidia/parakeet-tdt-0.6b-v2/discussions/3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/discussions/3)

**Code changes.** Same protocol/adapter/pipeline changes as every streaming
option, but built on NVIDIA's own chunked-buffered-inference recipe on top of
the checkpoint already vendored here, rather than a new model download.
`ParakeetTranscriber` (`engines/parakeet.py`) currently only implements
`transcribe_file` (the `FileTranscriber` seam) — this would need a second,
different class implementing the new streaming protocol, not an extension of
the existing one; the two use cases (idle-time batch job vs. live turn loop)
would keep separate adapters even sharing one model file.

**Compute cost / LLM contention.** Same footprint as the existing batch job:
CPU, ONNX INT8, no CUDA/cuDNN on the loader path (`engines/parakeet.py`'s own
docstring). Zero GPU contention. The only cost beyond Option 1/2 is the
accuracy loss from the forced `greedy` decode, and the fact that "buffered
streaming" is chunk-and-re-decode, not a truly incremental streaming decoder
— closer in spirit to Option 5 than to Options 1–3.

**License.** CC-BY-4.0 (already accepted in this repo — `README.md`).

**Latency.** Not published for the chunked/buffered configuration
specifically; NVIDIA's guidance is a workaround, not a benchmarked streaming
product.

**What it does NOT give you.** True incremental decoding — it is repeated
re-decode of a growing/sliding chunk, same category of cost as Option 5, just
on a model already in the dependency tree. No accuracy guarantee: the
`greedy` decode swap is explicitly a degradation from the default.

## Option 5 — Keep faster-whisper, wrap it in a streaming re-decode

**What it does.** hai-voice's live engine today (`engines/whisper.py`,
`FasterWhisperTranscriber`) has no true incremental mode, and neither does any
Whisper wrapper: faster-whisper, whisper.cpp, `whisper_streaming`, WhisperLive
and distil-whisper all re-decode a growing or sliding buffer rather than
streaming state forward. ufal's `whisper_streaming` uses a `LocalAgreement-n`
policy — confirmed directly: "if n consecutive updates, each with a newly
available audio stream chunk, agree on a prefix transcript, it is confirmed" —
and publishes 3.3s latency on its unsegmented long-form test set, with its own
docs warning that "each audio fragment is processed multiple times."
[github.com/ufal/whisper_streaming](https://github.com/ufal/whisper_streaming)

**Code changes.** Lowest-disruption option in one sense: `engines/whisper.py`
already exists and is the live engine in production use, so this is "wrap the
model already loaded" rather than adding a new engine dependency. Still needs
the same protocol addition and the same `_listen`/`_monitor` rewiring as every
other option — `LocalAgreement-n` needs to run per-chunk inside the streaming
call, buffering and re-decoding on a timer, which is real new logic in the
adapter even though the underlying model is unchanged.

**Compute cost / LLM contention.** CPU, same as today (`FasterWhisperTranscriber`
already defaults to CPU int8). Zero GPU contention. But the *repeated
re-decode* is the real cost here, not the device: every partial update
re-runs inference over the whole accumulated chunk, so CPU load scales with
utterance length in a way the truly-incremental CPU options (1–2) do not.

**License.** faster-whisper: MIT. `whisper_streaming`: check its own repo
license before adopting — not independently re-verified here beyond the
technical claims above.

**Latency.** 3.3s (unsegmented long-form, `whisper_streaming`'s own published
number) — see table; this is the slowest number of every option compared.

**What it does NOT give you.** Anything resembling the sub-second partials of
Options 1–3. 3.3 seconds is not "live" in the sense the owner asked for —
it's closer to "updates every few seconds," which may or may not be what a
partial-transcript preview needs to feel responsive.

## Option 6 — Moonshine

**What it does.** Useful Sensors' Moonshine is a sliding-window streaming
model aimed at edge devices, MIT licensed.

**Code changes.** Same shape as Options 1–2/5: new protocol, new adapter,
same pipeline rewiring.

**Compute cost / LLM contention.** CPU-class / edge-class by design — expect
similar contention properties to Options 1–2, but this was not independently
verified.

**License.** MIT (as given; not independently re-verified in this pass).

**Latency.** Could not be verified from the paper — see "what I could not
verify." Do not treat any latency number for Moonshine as established without
checking the paper yourself.

**What it does NOT give you.** A verified latency claim. This is the weakest
sourced option in the set; it's listed for completeness, not as a serious
candidate until someone reads the paper end to end.

## Option 7 — Adopt a pipeline framework (pipecat) instead of hand-rolling

**What it does.** pipecat is a different axis from Options 1–6 — it's not an
ASR engine, it's a frame-based pipeline architecture where interruption is a
first-class signal. Confirmed from its own frame reference and issue tracker:
`StartInterruptionFrame`/`StopInterruptionFrame`/`CancelFrame` flow through
the pipeline, `PipelineParams.allow_interruptions` and pluggable
`interruption_strategies` control the behaviour, and `UserStartedSpeakingFrame`
is described as usually already carrying transcriptions with it — i.e. the
framework assumes continuous ASR is already wired in, the same dependency
every option above has to add by hand.
[github.com/pipecat-ai/pipecat](https://github.com/pipecat-ai/pipecat),
[reference-server.pipecat.ai frame reference](https://reference-server.pipecat.ai/en/stable/api/pipecat.frames.frames.html)

**Code changes.** The largest of any option here, and the one this repo has
already argued against once: `README.md`'s own "Why no Pipecat (yet)" section
says pipecat's interruption model is "a large dependency tree and an event
loop bought for one rule ... that is twenty lines here," and that adopting it
would mean wrapping the existing engine seams (`interfaces.py`) inside
pipecat `FrameProcessor`s rather than extending `VoicePipeline` directly. That
reasoning was written before "show a live partial transcript" was a
requirement — pipecat's frame model is arguably a better fit for a
continuously-updating partial than bolting a second protocol onto
`Transcriber`, but it does not remove the need to also pick one of Options
1–6 as the actual streaming ASR engine underneath it; pipecat has no ASR of
its own, it orchestrates one.

**Compute cost / LLM contention.** Whatever the chosen ASR/TTS plugins cost —
pipecat itself adds an async event loop and frame-passing overhead, not GPU
load. Self-hostable, runs fully offline if every plugin chosen is local.

**License.** Not independently re-verified here.

**Latency.** Not applicable — pipecat is orchestration, not a model.

**What it does NOT give you.** A smaller diff. It replaces `_listen`/`_speak`/
`_monitor` with a different architecture rather than extending them, and it
still needs one of Options 1–6 underneath it to actually stream.

## Option 8 — Replace the core with Kyutai Moshi (full-duplex)

**What it does.** Confirmed directly from Kyutai's repo: Moshi "models two
streams of audio: one corresponds to Moshi speaking, and the other one to the
user speaking," with a stated theoretical latency of 160ms (80ms Mimi frame +
80ms acoustic delay) and a practical measured latency "as low as 200ms on an
L4 GPU." Models are CC-BY-4.0; the code is MIT (Python) / Apache-2.0 (Rust).
[github.com/kyutai-labs/moshi](https://github.com/kyutai-labs/moshi)

**Code changes.** This is not an addition to `hai_voice`'s engine set — it is
a replacement of the whole turn loop's shape. Moshi is not a `Transcriber` or
a `Synthesizer` plugged behind `interfaces.py`'s seams: it is the language
model, generating speech-in/speech-out directly, with no separate STT → LLM →
TTS pipeline for `VoicePipeline` to orchestrate. Adopting it means Moshi
*becomes* `ChatClient`'s replacement at the architecture level, not something
that fits inside `Transcriber`/`Synthesizer`. `pipeline.py`'s whole
listen/transcribe/reply/speak structure stops applying.

**Compute cost / LLM contention.** This is not "contention" with the local
LLM — it *is* a full replacement for the local LLM in the voice path. Whatever
local model currently answers `ChatClient.reply` would no longer be in the
loop for voice turns; Moshi's own weights carry the reasoning. Needs a GPU
that can hold its weights and hit the L4-class latency figure above — this
was measured on an L4, not this machine's hardware.

**License.** CC-BY-4.0 (models), MIT/Apache-2.0 (code).

**Latency.** 160ms theoretical / ~200ms measured on an L4 GPU — the fastest
number on this whole page, and the reason it's here at all despite being
architecturally the most disruptive option.

**What it does NOT give you.** Compatibility with the rest of this repo's
design. Every other option keeps `ChatClient` as an external, swappable core —
"the core is just the chat-completions URL it talks to," per this repo's own
`README.md`. Moshi throws that away: adopting it is choosing a different
voice assistant, not adding a feature to this one. It is included because the
owner asked for full-duplex/low-latency options to be laid out honestly, not
because it fits the stated architecture.

## Measured on this machine (2026-09-08)

Options 1 and 2 were the only two on this page whose latency was unverifiable
from published sources, and they are also the two the recommendation rests on,
so they were run rather than cited. `scripts/live_asr_check.py` drives all four
engines through the same harness; reproduce with:

```
UV_PROJECT_ENVIRONMENT=.venv-live uv run --group live --no-sync \
    python scripts/live_asr_check.py
```

Three sentences of 3.3–4.1s, rendered by espeak-ng (`en-us`, 150 wpm), CPU only,
no GPU involved. `RTFx` is audio duration over decode time: 16 means sixteen
seconds of speech decoded per second of CPU, and anything above 1 keeps up with
a speaker. `First partial` is wall-clock from the first 100ms frame fed until
the recogniser first returns non-empty text. `Overlap` is the fraction of the
reference's words that came back in any order — not a word error rate, and on
three sentences it is an indication, not a WER.

| Engine | Shape | First partial | Decode / utterance | RTFx | Overlap (3 sentences) |
|---|---|---|---|---|---|
| sherpa-onnx streaming Zipformer 20M int8 | streaming | 47ms (30–64) | 0.122s | 29.4 | 0.00 / 0.50 / 0.82 |
| sherpa-onnx streaming Zipformer 70M int8 | streaming | 54ms (47–63) | 0.233s | 15.5 | 0.67 / 0.75 / 0.91 |
| vosk-model-small-en-us-0.15 | streaming | 270ms (245–283) | 1.049s | 3.5 | 1.00 / 0.83 / 0.64 |
| Parakeet TDT 0.6B v3 int8 (batch, in use today) | batch | n/a — API exposes none | 1.252s | 3.1 | 1.00 / 1.00 / 1.00 |
| distil-small.en (batch, in use today) | batch | n/a — API exposes none | 0.995s | 3.6 | 1.00 / 1.00 / 0.91 |

Both streaming engines expose real incremental results, so the first-partial
column is measured rather than inferred. Neither batch engine does: faster-whisper
and onnx-asr both return only a finished transcript, so there is no number to
report for them and none is invented.

**The streaming engines are fed 0.5s of silence before and after the sentence,
and the batch engines are not.** That is not a thumb on the scale. A microphone
stream is already running when speech starts, so a cache-based streaming encoder
always has lead-in; espeak's file begins on the first phoneme instead, and
without the padding the 70M model loses its opening words ("BROWN FOX STUMP
SOBER THE LAZY NOG" becomes "THE WIG BROWN FOX JUMP SOBER THE LAZY DOG"). The
decode clock still includes the padding while RTFx is computed against the
unpadded sentence, so the streaming figures are understated, not flattered.

**Read the accuracy column as a floor, not as WER.** espeak-ng is synthetic
robotic speech: both batch engines handle it perfectly, and the streaming models
clearly do not, which is itself the finding — the smaller and more specialised
the model, the worse it copes with a voice unlike its training data. Given the
same audio, the 70M sherpa-onnx checkpoint transcribes its own repo's human
sample verbatim ("AFTER EARLY NIGHTFALL THE YELLOW LAMPS WOULD LIGHT UP HERE AND
THERE THE SQUALID QUARTER OF THE BROTHELS"), so the wiring is right and the low
scores are the voice. What the numbers establish is the latency question, which
was the blocker; a real accuracy comparison needs recorded human speech and is
not what this measured.

**The 20M model is out.** It is the fastest thing on this page and it returned
an empty string for one of three sentences. It is listed so the size/accuracy
knee is visible, not as a candidate.

## Comparison table

| Option | Latency | Source | Compute | GPU contention w/ local LLM | License | Code seams touched |
|---|---|---|---|---|---|---|
| 1. sherpa-onnx streaming Zipformer | first partial 47ms (20M) / 54ms (70M), RTFx 29 / 16 | measured here 2026-09-08, see above | CPU (ONNX Runtime) | none | Apache-2.0 | new streaming protocol, new adapter, `_listen`/`_monitor` |
| 2. Vosk | first partial 270ms, RTFx 3.5 | measured here 2026-09-08, see above | CPU, ~40MB model | none | Apache-2.0 | same as above |
| 3a. FastConformer hybrid streaming multi | 0/80/480/1040ms (selectable) | [HF card](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi) | GPU (cache-aware, no CPU RTF claimed) | yes, continuous while mic open | CC-BY-4.0 | same + heavier NeMo/ONNX runtime |
| 3b. parakeet_realtime_eou_120m-v1 | p50 160ms / p90 280ms | [HF card](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1) | GPU | yes | NVIDIA Open Model License (not CC-BY) | same |
| 3c. nemotron-3.5-asr-streaming-0.6b | chunk sizes 80/160/320/560/1120ms | [HF card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | GPU | yes | open weights (not individually re-checked) | same |
| 4. Parakeet TDT via buffered streaming | not published for this config | [HF discussion](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/discussions/3) | CPU (ONNX INT8, existing dependency) | none | CC-BY-4.0 | same + accuracy loss from forced greedy decode |
| 5. faster-whisper + LocalAgreement-n wrapper | 3.3s (unsegmented long-form) | [ufal/whisper_streaming](https://github.com/ufal/whisper_streaming) | CPU, repeated re-decode scales with utterance length | none | MIT (faster-whisper); wrapper license unverified | same, built on existing engine |
| 6. Moonshine | unverified — do not use uncited | — | CPU/edge (unverified) | none (unverified) | MIT (as given) | same |
| 7. pipecat (architecture, not ASR) | n/a | [pipecat frame ref](https://reference-server.pipecat.ai/en/stable/api/pipecat.frames.frames.html) | depends on plugins chosen | depends on plugins chosen | not re-verified | replaces `_listen`/`_speak`/`_monitor`, still needs an option above underneath |
| 8. Kyutai Moshi (full-duplex core swap) | 160ms theoretical / ~200ms on L4 | [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi) | GPU, replaces the local LLM in the voice path | n/a — it *is* the model, not an add-on | CC-BY-4.0 (models) / MIT+Apache-2.0 (code) | replaces the whole turn loop, not `interfaces.py` seams |

## What I could not verify

- **Moonshine's latency figures** — explicitly could not be confirmed from
  the paper in the original research pass; do not cite a number for it
  without reading the paper directly.
- ~~sherpa-onnx and Vosk's actual latency numbers on this hardware~~ —
  **measured 2026-09-08**, see "Measured on this machine" above: sherpa-onnx
  first partial 47ms (20M) / 54ms (70M) at 29x / 16x real time, Vosk 270ms at
  3.5x, all CPU-only. Both expose genuine incremental results. What is still
  unmeasured is their **accuracy on human speech**: the harness speaks through
  espeak-ng, which both batch engines transcribe perfectly and both streaming
  engines do not, so the overlap scores above (0.00–0.91 sherpa-onnx, 0.64–1.00
  Vosk) are a floor set by a synthetic voice rather than a WER. Recorded human
  audio is what would close that, and it is the one thing on this page that
  cannot be regenerated from a script.
- **Whether the GPU cache-aware NeMo streaming checkpoints (Option 3) run
  acceptably on CPU at all.** Their published latency figures are GPU
  numbers; none of the three model cards checked claims or measures a
  real-time factor on CPU. This was not in the original research list — it
  surfaced while verifying Option 3 and matters directly for the "does it
  contend with the LLM" question, so it belongs here rather than being
  silently assumed either way.
- **`whisper_streaming`'s own license**, and pipecat's license — not
  individually re-checked in this pass; verify before adopting either.
- **Nemotron-3.5-ASR-streaming-0.6b's precise license terms** — described by
  NVIDIA as open weights, inspectable and fine-tunable without per-call
  billing, but the exact license name was not individually pulled the way it
  was for the other two NeMo-family checkpoints.
- **LiveKit Agents' hosting requirements** — carried over from the original
  research list ("needs a LiveKit server, heavy for a single-machine
  sidecar") and not independently re-verified in this pass; it's omitted from
  the numbered options above because a version needing a hosted server does
  not fit "local sidecar" on its face, but that framing itself is unverified.

## Recommendation, and why it might be wrong

**If I had to pick one:** Option 1 (sherpa-onnx streaming Zipformer) or Option
2 (Vosk) over everything else, paired with the architecture change common to
every option — a streaming protocol next to `Transcriber` and the
`_listen`/`_monitor` rewiring described above, built directly into
`VoicePipeline` rather than pulled in via pipecat. Reasoning: the stated
constraint that dominates every other tradeoff on this page is GPU contention
with the local LLM, and that constraint eliminates Option 3 and Option 8
outright — both are continuously GPU-resident for as long as the mic is open,
which is a different cost shape from the existing batch Parakeet job that
only touches the GPU idle-triggered and alone (and Parakeet's batch job is
CPU anyway). Option 4 and Option 5 are both CPU and zero-contention, but both
pay for it with repeated re-decode rather than true incremental streaming —
Option 4 additionally forces a documented accuracy downgrade (`greedy_batch`
→ `greedy`), and Option 5's own published number (3.3s) is far from "live."
Options 1 and 2 are the only ones on this page that are simultaneously
CPU-only (zero LLM contention), architecturally real-time (incremental
decode, not chunk re-decode), and cheap to add (Apache-2.0, no new pipeline
framework). Between them: Vosk if the accuracy of the smaller model turns out
to be enough for a *preview* transcript (its actual use case, not a
transcript of record), sherpa-onnx if accuracy on the live turn matters more
than footprint, since it is the more capable of the two transducer classes at
similar CPU-only cost.

**What would make this the wrong pick:**

- If accuracy on the live turn's transcript matters as much as the offline
  batch job's does — CPU streaming transducers are behind Whisper/Parakeet-
  class models on WER, and neither Option 1 nor Option 2's number was
  independently benchmarked here. If the owner finds the live partial reads
  as noticeably worse than what `FasterWhisperTranscriber` already produces
  today, that's a real cost this document did not measure, only flagged.
- If sub-200ms latency is actually the bar (a genuine full-duplex,
  interruption-anywhere feel) rather than "partials that keep up with normal
  speech" — nothing CPU-only on this page competes with Option 3b's 160/280ms
  or Option 8's 160-200ms. Buying that latency means accepting GPU contention
  with the local LLM as the price, which is exactly the tradeoff this
  constraint was written to avoid, but it is a real tradeoff, not a wrong
  one, if low latency turns out to matter more than the LLM's scheduling
  smoothness.
- If the machine ever moves to more GPU headroom, or the local LLM's own
  latency requirements turn out to tolerate the jitter, Option 3's numbers
  (verified, sourced, and meaningfully better than anything CPU-only here)
  become the more defensible pick on pure quality/latency grounds — this
  recommendation is a bet on the contention constraint mattering more than it
  might.
