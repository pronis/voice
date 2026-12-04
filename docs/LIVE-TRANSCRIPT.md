# The live transcript: what it does, and what it does not

Since 2026-09-08 hai-voice can show a transcript of your speech while you are still speaking, and it keeps the words you say when you interrupt an answer rather than only noticing that you interrupted. This page is the honest account of both: how they work, and every limit that is known rather than guessed at.

It is written to be read before anyone builds on this — a transcript strip in a window, a barge-in that answers the interruption — because several of the limits below are the kind that look like a bug in the consumer.

## How it works, in one pass

A batch speech recogniser takes a complete utterance and returns a complete string. That is fine for a voice note and useless for a live preview: there is no "so far" to show. So there are now two seams side by side in `src/pronis_voice/interfaces.py`. `Transcriber` is the batch one and still produces the transcript a turn is answered from. `StreamingTranscriber` is the live one:

- `accept_frame(frame)` takes one frame of audio and returns the transcript so far, or nothing when the decoder has nothing new to say.
- `finish()` says the audio has stopped, decodes whatever is still buffered, and returns the final text.
- `reset()` clears the decoder for the next utterance.

The turn loop in `src/pronis_voice/pipeline.py` feeds both. While you speak, each frame goes to the live decoder and the growing text lands on `turn.partial_transcript`. While an answer is playing, the frames that arrive over it go to the same decoder, so when the voice activity detector says you have interrupted, `turn.interruption` holds what you actually said instead of an `interrupted = True` flag and nothing else.

The engine behind it is Nemotron Speech Streaming 0.6B, int8, on CPU, through sherpa-onnx. It replaced the 70M streaming Zipformer on 2026-09-11 for one reason: the Zipformer's live text was visibly worse than the final transcript that overwrote it, which is what a person reading the line actually notices. On the three check sentences the Zipformer scores 0.67 / 0.75 / 0.91 and the 0.6B model scores 1.00 / 1.00 / 1.00 — the same as the batch engines. The cost is paid where nobody is watching a clock: first partial about 260 ms instead of 50, 957 MB resident instead of a fraction of that, and 2.8 seconds from process start to the first decode. `HAI_VOICE_STREAM_MODEL=zipformer-70m` puts the old model back on a machine that cannot spare the memory.

## `finish()` is not decoration

A streaming transducer needs audio _after_ a word before it will commit to that word. When the speaker stops, the engine is still holding an undecoded tail, and sherpa-onnx's own documentation says to push roughly 0.4 seconds of silence through it, or declare the input finished, before that tail appears.

Without `finish()`, every utterance would quietly lose its ending, and it would look like a model that mishears the last word rather than a missing call. This is why the seam has three methods and not two.

## Limits

### The measured accuracy is a floor, not a word error rate

The check harness speaks through `espeak-ng`, a synthetic voice, and three sentences are three sentences. The streaming engine now scores the same 1.00 as the two batch engines there, which says it is working rather than that it is perfect: synthetic speech is unusually hard for a small streaming transducer and unusually easy for a large model, so the harness both flattered the 0.6B model and punished the 70M one. Establishing real accuracy needs recorded human speech, and that is the one input a script on this machine cannot generate. Until someone records it, treat the overlap column as "the engine is working".

### The live text looks different from the final text

This used to be the loudest limit here: the 70M Zipformer returned upper case with no punctuation (`THE WIG BROWN FOX JUMP SOBER THE LAZY DOG`) where the batch transcriber returns ordinary cased prose, so the line flipped style the moment the final text arrived. The 0.6B model returns cased, punctuated text of its own, and measured 2026-09-11 its output on all three check sentences is identical to the batch engines' — the swap is invisible.

The seam still promises a string and no particular form, so this is a property of today's engine, not a guarantee. A consumer that cares should still replace the text it is showing rather than assume the two agree.

It is close enough that hai-surface now takes the `--stream` process's own closing line as the transcript by default and never re-decodes the recording (`HAI_VOICE_DOUBLE_SHOT` buys the second pass back). That is a decision about today's English-only model, and the reason the second pass is a setting rather than a deletion: `--transcribe` has 99 languages and this has one.

### The text may rewrite itself, not only grow

The guarantee is that the transcript never gets _shorter_, not that it only ever gains a suffix. A beam search can revise a word it decoded earlier, and when it does, the longer corrected version is the better one to show — suppressing it to preserve a strict prefix would keep displaying text the engine already knows is wrong.

So a consumer replaces the text it is displaying rather than appending to it. An implementation whose engine can return something shorter suppresses that itself; the caller is never shown a retreat.

Worth knowing about the engine this was instrumented against (the 70M Zipformer): across the check sentences its raw output never once came back shorter or non-prefix under sherpa-onnx's default greedy decoding. The suppression is insurance against the beam-search decoder and against an API that makes no promise — it has been exercised against a fake, not against this model.

### `finish()` sometimes returns exactly the last partial

It revealed a genuinely unseen ending in one of three check sentences; the other two were already complete at the final frame. Returning the same string is a normal outcome and not a failure to decode.

### The interrupting sentence is not carried into the next turn

`turn.interruption` holds what was heard up to the moment playback stopped. The rest of that sentence is still unread in the audio stream and is decoded as the next turn's own utterance. Nothing stitches the two together. So the system hears that you interrupted and what you began to say, and then treats the remainder as a fresh question.

Until a live session existed there was no next turn to stitch onto at all, and that was the honest reason nothing did it. Since `--live`, that reason is gone and a different one is left, which is worth stating because it is a judgement rather than a gap: the two halves are not the same kind of text. `turn.interruption` comes from the streaming decoder — upper case, unpunctuated, and measured only against a synthetic voice — while the next turn's transcript comes from the batch one. Gluing them makes one sentence in two registers and hands it to a language model as though it were a quotation.

Whether that reads better than treating the remainder as a fresh question is a question about real speech, and real recorded speech is the one input this repository has never had. So it stays unstitched deliberately, and the first live session is what should settle it.

### An engine that emits text on silence would still be fed

The decoder receives every frame that arrives under a playing answer, including silence, because a streaming decoder wants continuous audio for context. Only the voice activity detector decides that an interruption happened, so a chatty decoder cannot put words on a turn nobody interrupted — but it is fed regardless, and an engine that hallucinates would be doing that work. If one ever does, the guard belongs in that engine's adapter.

### The live engine is not installed by default

sherpa-onnx lives in the non-default `live` dependency group and in a separate environment, `.venv-live`. The ordinary test suite runs against stand-ins with no model and no network, and the repository gate deliberately has no speech engine installed at all. The real weights are exercised by `.conductor-postcheck` instead. A missing package or model is reported as an absence, never as a failure.

Note also that `pip install sherpa-onnx` on its own is not enough: the wheel declares a companion package `sherpa-onnx-core`, its source distribution declares nothing, and resolving without it produces an import error about a missing `libonnxruntime.so`. Both names are pinned in `pyproject.toml`.

### It is off by default outside `--live`

`build_pipeline` in `src/pronis_voice/assembly.py` takes `live_transcript=False`. Passing `True` builds the streaming decoder and fills both fields; leaving it alone gives exactly the pipeline that existed before this work. It is off by default because it is a second engine and a second model download, and because a turn is answered from the batch transcript either way. `--live` turns it on, being the one mode with somebody watching.

### Nothing carries a partial to another process

Inside the process, a partial is no longer stuck on the turn object: `session.announce_partials(pipeline, callback)` reports every one as it is decoded, `finish()`'s tail included, and `--live` uses that to redraw the line while you speak. What does not exist is anything that carries them _out_ — no socket, no bus signal, no event — so the transcript strip in hai-surface still has nothing to subscribe to.

That is deliberate rather than unfinished. Until `--live` existed there was no process to publish from, and building the event against a file converter would have burst every partial out faster than the audio it described, to nobody. That particular objection is now gone; the remaining one is smaller and still real: **`--live` has never been run.** Committing an event shape means committing to what the partials look like in a live session — how often they arrive, how much they revise, whether the lead-in makes the first word usable — and every one of those is a claim about a program nobody has watched yet.

So the order is: run it, watch what it actually produces, then define the event out of that. `announce_partials` is the seam it will attach to, and a publisher is a callback rather than a new interface, which is the cheap half of the work. The expensive half is knowing what to publish, and one real session buys more of that than any amount of design does.
