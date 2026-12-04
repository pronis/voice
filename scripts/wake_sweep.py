"""Run a raw microphone recording through the keyword spotter at several settings.

For tuning the wake word on a real voice and room: record yourself saying the
phrase N times with pauses, then see which settings hit N without firing on the
rest. Prints the recording's level first, so a mic that is too quiet shows up
before the thresholds are blamed.

    timeout 75 parec --raw --format=s16le --rate=16000 --channels=1 > wake.raw
    .venv-live/bin/python scripts/wake_sweep.py wake.raw [--variant "HEY JARVEES" ...]

Each `--variant` adds a spelling as a second keyword with the same label, which
is how an accent the English model does not expect is met (sherpa fires on any).
"""

from __future__ import annotations

import argparse
import itertools
import math
import pathlib
import tempfile
from array import array

from pronis_voice.audio import SAMPLE_RATE, frames, to_float
from pronis_voice.engines import sherpa_kws


def level(samples: array) -> tuple[float, float]:
    """RMS and peak in dBFS."""
    peak = max(abs(s) for s in samples) or 1
    rms = math.sqrt(sum(s * s for s in samples) / len(samples)) or 1
    return 20 * math.log10(rms / 32768), 20 * math.log10(peak / 32768)


def spotter(model: pathlib.Path, lines: list[str], score: float, threshold: float):
    import sherpa_onnx

    with tempfile.NamedTemporaryFile("w", suffix=".txt") as keywords:
        keywords.write("\n".join(lines) + "\n")
        keywords.flush()
        graph = sherpa_kws.GRAPH
        return sherpa_onnx.KeywordSpotter(
            tokens=str(model / "tokens.txt"),
            encoder=str(model / graph.format(part="encoder")),
            decoder=str(model / graph.format(part="decoder")),
            joiner=str(model / graph.format(part="joiner")),
            keywords_file=keywords.name,
            num_threads=1,
            keywords_score=score,
            keywords_threshold=threshold,
        )


def hits(kws, samples: array) -> list[float]:
    """Seconds into the recording at which the spotter fired."""
    stream, fed, times = kws.create_stream(), 0, []
    for frame in frames(samples, 512):
        stream.accept_waveform(SAMPLE_RATE, to_float(frame))
        fed += len(frame)
        while kws.is_ready(stream):
            kws.decode_stream(stream)
            if kws.get_result(stream):
                times.append(round(fed / SAMPLE_RATE, 1))
                kws.reset_stream(stream)
    return times


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", help="raw s16le mono 16 kHz, as parec --raw writes it")
    parser.add_argument("--phrase", default=sherpa_kws.DEFAULT_PHRASE)
    parser.add_argument("--variant", action="append", default=[], help="another spelling")
    args = parser.parse_args()

    samples = array("h", pathlib.Path(args.recording).read_bytes())
    assert len(samples) > SAMPLE_RATE, "under a second of audio: was the recording empty?"
    rms, peak = level(samples)
    print(f"{len(samples) / SAMPLE_RATE:.0f} s, RMS {rms:.0f} dBFS, peak {peak:.0f} dBFS")

    import sentencepiece

    model = sherpa_kws.fetch_model()
    bpe = sentencepiece.SentencePieceProcessor(model_file=str(model / "bpe.model"))
    label = "_".join(args.phrase.upper().split())

    def line(text: str) -> str:
        pieces = bpe.encode(" ".join(text.upper().split()), out_type=str)
        return f"{' '.join(pieces)} @{label}"

    sets = {"phrase": [line(args.phrase)]}
    if args.variant:
        sets["+variants"] = [line(args.phrase)] + [line(v) for v in args.variant]
    for name, lines in sets.items():
        print(f"-- {name}: {lines}")
        for score, threshold in itertools.product((1.0, 2.0, 3.0), (0.25, 0.1, 0.05)):
            times = hits(spotter(model, lines, score, threshold), samples)
            print(f"score {score} threshold {threshold}: {len(times):2} fires at {times}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
