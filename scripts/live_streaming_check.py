#!/usr/bin/env python3
"""Drive the sherpa-onnx ADAPTER -- not the library -- against real speech.

`scripts/live_asr_check.py` proves the library turns audio into words. What it
never touches is `pronis_voice.engines.sherpa_onnx`, which is the object the
pipeline actually holds. Under `tests/` that adapter is driven by a fake
recogniser, which proves the sample conversion and the monotonic guard and
nothing whatever about the model.

So this runs the four promises of the `StreamingTranscriber` seam past the real
weights: partials arrive, they only grow, `finish()` returns a final that
extends the last partial, and `reset()` genuinely clears the decoder between two
utterances.

The sentences, the renderer and the overlap score are imported from
`live_asr_check` rather than copied, so the two checks cannot drift apart.

There is no accuracy floor here. The 70M streaming Zipformer scores 0.67-0.91 on
these sentences by design (docs/STREAMING-OPTIONS.md) -- that is the price of a
decoder that answers in 54 ms, and it is a number to read, not a bar to clear.
What is graded is the seam.

Lead silence but no trailing silence, and that asymmetry is the point: a mic
stream is already running before the first phoneme, but the VAD ends an
utterance close to the last word, so the tail exists only behind the padding
`finish()` adds. Feeding trailing silence would hand `finish()` a stream that
had already decoded everything and grade nothing.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run --group live --no-sync \
        python scripts/live_streaming_check.py
"""

from __future__ import annotations

import itertools
import pathlib
import shutil
import sys
import tempfile
from array import array

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import live_asr_check as batch  # noqa: E402  -- the sys.path line above is what makes it importable

from pronis_voice.audio import from_float  # noqa: E402
from pronis_voice.engines.sherpa_onnx import load  # noqa: E402


def frames(wav: pathlib.Path):
    """The utterance as PCM16 frames, lead silence first -- what the pipeline delivers."""
    samples = array("h", [0] * int(batch.RATE * batch.LEAD_SECONDS))
    samples.extend(from_float(batch.load_16k(wav)))
    step = int(batch.RATE * batch.FRAME_SECONDS)
    for start in range(0, len(samples), step):
        yield samples[start : start + step]


def utterance(transcriber, wav: pathlib.Path) -> tuple[list[str], str | None]:
    partials = [p for p in (transcriber.accept_frame(f) for f in frames(wav)) if p is not None]
    return partials, transcriber.finish()


def faults(partials: list[str], final: str | None) -> list[str]:
    if not partials:
        return ["no partial ever arrived -- the decoder said nothing while the speaker spoke"]
    problems = []
    for earlier, later in itertools.pairwise(partials):
        if len(later) <= len(earlier):
            problems.append(f"a partial did not grow: {earlier!r} -> {later!r}")
    if final is None:
        problems.append("finish() returned None after partials had arrived")
    elif not final.startswith(partials[-1]):
        problems.append(f"finish() did not extend the last partial: {partials[-1]!r} -> {final!r}")
    return problems


def main() -> int:
    if not shutil.which("espeak-ng"):
        print("STREAMING ADAPTER ABSENT -- espeak-ng is not installed, nothing to speak")
        return 0
    try:
        transcriber = load(local_files_only=True)
    except Exception as error:  # a missing package or weight is an absence, not a failure
        print(f"STREAMING ADAPTER ABSENT -- {type(error).__name__}: {error}")
        return 0

    problems: list[str] = []
    with tempfile.TemporaryDirectory() as raw:
        tmp = pathlib.Path(raw)
        finals = []
        for i, sentence in enumerate(batch.SENTENCES):
            wav = tmp / f"streaming-{i}.wav"
            batch.render(sentence, wav)
            transcriber.reset()
            partials, final = utterance(transcriber, wav)
            finals.append(final)
            problems += faults(partials, final)
            tail = " tail only finish() saw," if final and final != partials[-1] else ""
            print(
                f"  sherpa-adapter {len(partials)} partials,{tail}"
                f" overlap {batch.overlap(sentence, final or ''):.2f}  final: {final!r}"
            )

        # The reset proof: the same instance, the same audio, twice. A decoder that
        # kept state would carry the other two sentences into this transcript.
        transcriber.reset()
        again = utterance(transcriber, tmp / "streaming-0.wav")[1]
        if again != finals[0]:
            problems.append(f"reset() left state behind: {finals[0]!r} then {again!r}")
        else:
            print(f"  sherpa-adapter reset: the same utterance decodes the same twice, {again!r}")

    if problems:
        print("STREAMING ADAPTER FAILED: " + "; ".join(problems))
        return 1
    print(f"STREAMING ADAPTER OK -- the seam holds over {len(batch.SENTENCES)} real utterances")
    return 0


if __name__ == "__main__":
    sys.exit(main())
