# The live transcript: what it does, and what it does not

Since 2026-09-08 hai-voice can show a transcript of your speech while you are
still speaking, and it keeps the words you say when you interrupt an answer
rather than only noticing that you interrupted. This page is the honest account
of both: how they work, and every limit that is known rather than guessed at.

It is written to be read before anyone builds on this — a transcript strip in a
window, a barge-in that answers the interruption — because several of the limits
below are the kind that look like a bug in the consumer.

## How it works, in one pass

A batch speech recogniser takes a complete utterance and returns a complete
string. That is fine for a voice note and useless for a live preview: there is
no "so far" to show. So there are now two seams side by side in
`src/hai_voice/interfaces.py`. `Transcriber` is the batch one and still produces
the transcript a turn is answered from. `StreamingTranscriber` is the live one:

- `accept_frame(frame)` takes one frame of audio and returns the transcript so
  far, or nothing when the decoder has nothing new to say.
- `finish()` says the audio has stopped, decodes whatever is still buffered, and
  returns the final text.
- `reset()` clears the decoder for the next utterance.

The turn loop in `src/hai_voice/pipeline.py` feeds both. While you speak, each
frame goes to the live decoder and the growing text lands on
`turn.partial_transcript`. While an answer is playing, the frames that arrive
over it go to the same decoder, so when the voice activity detector says you
have interrupted, `turn.interruption` holds what you actually said instead of an
`interrupted = True` flag and nothing else.

The engine behind it is sherpa-onnx's 70M streaming Zipformer, on CPU. It was
chosen by measurement — see `STREAMING-OPTIONS.md` — mainly for producing its
first partial in about 54 milliseconds where the alternative took 282.

## `finish()` is not decoration

A streaming transducer needs audio *after* a word before it will commit to that
word. When the speaker stops, the engine is still holding an undecoded tail, and
sherpa-onnx's own documentation says to push roughly 0.4 seconds of silence
through it, or declare the input finished, before that tail appears.

Without `finish()`, every utterance would quietly lose its ending, and it would
look like a model that mishears the last word rather than a missing call. This is
why the seam has three methods and not two.

## Limits

### The measured accuracy is a floor, not a word error rate

The check harness speaks through `espeak-ng`, a synthetic voice. On those
sentences the two batch engines score a perfect 1.00 and the streaming engine
scores 0.67 to 0.91. It is tempting to read that as a quality ranking. It is not
one: synthetic speech is unusually hard for a small streaming transducer and
unusually easy for a large batch model, so the gap is inflated by the test
material.

What those numbers legitimately support is the latency comparison, which is what
the engine was chosen on. Establishing real accuracy needs recorded human speech,
and that is the one input a script on this machine cannot generate. Until someone
records it, treat the overlap column as "the engine is working", not as "the
engine is 0.67 good".

### The live text looks different from the final text

sherpa-onnx returns upper case with no punctuation:

    THE WIG BROWN FOX JUMP SOBER THE LAZY DOG

The batch transcriber returns ordinary cased, punctuated prose. So anything that
shows the live partial and then replaces it with the final transcript will show a
visible flip in style, and the seam says nothing about this — it promises a
string and no particular form. A consumer that cares should case the partial
itself rather than expecting the engines to agree.

### The text may rewrite itself, not only grow

The guarantee is that the transcript never gets *shorter*, not that it only ever
gains a suffix. A beam search can revise a word it decoded earlier, and when it
does, the longer corrected version is the better one to show — suppressing it to
preserve a strict prefix would keep displaying text the engine already knows is
wrong.

So a consumer replaces the text it is displaying rather than appending to it. An
implementation whose engine can return something shorter suppresses that itself;
the caller is never shown a retreat.

Worth knowing about the current engine specifically: instrumented across the
check sentences, sherpa's raw output never once came back shorter or non-prefix
under its default greedy decoding. The suppression is insurance against the
beam-search decoder and against an API that makes no promise — it has been
exercised against a fake, not against this model.

### `finish()` sometimes returns exactly the last partial

It revealed a genuinely unseen ending in one of three check sentences; the other
two were already complete at the final frame. Returning the same string is a
normal outcome and not a failure to decode.

### The interrupting sentence is not carried into the next turn

`turn.interruption` holds what was heard up to the moment playback stopped. The
rest of that sentence is still unread in the audio stream and is decoded as the
next turn's own utterance. Nothing stitches the two together. So the system hears
that you interrupted and what you began to say, and then treats the remainder as
a fresh question.

This is the same missing piece as the section at the end, not a second one:
`run_turn` is called once per file and returns, so today there is no next turn to
stitch onto. Both gaps close when a live capture session exists, and neither is
worth building against the file entry point before then.

### An engine that emits text on silence would still be fed

The decoder receives every frame that arrives under a playing answer, including
silence, because a streaming decoder wants continuous audio for context. Only the
voice activity detector decides that an interruption happened, so a chatty
decoder cannot put words on a turn nobody interrupted — but it is fed regardless,
and an engine that hallucinates would be doing that work. If one ever does, the
guard belongs in that engine's adapter.

### The live engine is not installed by default

sherpa-onnx lives in the non-default `live` dependency group and in a separate
environment, `.venv-live`. The ordinary test suite runs against stand-ins with no
model and no network, and the repository gate deliberately has no speech engine
installed at all. The real weights are exercised by `.conductor-postcheck`
instead. A missing package or model is reported as an absence, never as a
failure.

Note also that `pip install sherpa-onnx` on its own is not enough: the wheel
declares a companion package `sherpa-onnx-core`, its source distribution declares
nothing, and resolving without it produces an import error about a missing
`libonnxruntime.so`. Both names are pinned in `pyproject.toml`.

### It is off by default, and nothing publishes it yet

`build_pipeline` in `src/hai_voice/assembly.py` takes `live_transcript=False`.
Passing `True` builds the streaming decoder and fills both fields; leaving it
alone gives exactly the pipeline that existed before this work. It is off by
default because it is a second engine and a second model download, and because a
turn is answered from the batch transcript either way.

What is genuinely missing is the last hop: the partial transcript reaches
`turn.partial_transcript` and stops there. Nothing publishes it, so no other
process can see it, and the transcript strip in hai-surface has nothing to
subscribe to.

It is worth being precise about why, because the obvious reading is wrong. The
missing piece is not an event shape that somebody needs to agree on. It is that
**there is no process to publish from.** hai-voice is a library with one entry
point, `python -m hai_voice in.wav out.wav`: a file goes in, a file comes out,
and it exits. It declares no dependencies, opens no socket, and has never
touched audio hardware — `BATCH.md` has said since the first batch that the
microphone and speaker paths do not exist.

A partial transcript only means anything against a clock. Wired to the entry
point that exists today, every partial of a file would be emitted in one burst,
faster than the audio it describes, to a surface with nobody listening. The
event would be correct and useless, and it would then be a published contract
that the real microphone loop has to honour before that loop has taught anyone
what it needs.

So the order is: a live capture session first — something that holds a
microphone, runs turns continuously, and stays alive between them — and the
event defined against it, out of what it actually knows. Until that exists, the
transcript strip is blocked on a running program, not on a schema, and building
the schema first would not unblock it by a single day.
