"""`python -m hai_voice in.wav out.wav` — one turn, file in, file out.

The same entry point serves the review-day mic run: record a WAV, run this,
play the WAV back. No hardware is touched here.
"""

from __future__ import annotations

import argparse
import sys

from .assembly import build_pipeline
from .audio import SAMPLE_RATE, frames, read_wav, write_wav
from .gateway import DEFAULT_BASE_URL


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hai-voice", description=__doc__.splitlines()[0])
    parser.add_argument("input", help="16-bit mono WAV to answer")
    parser.add_argument("output", help="where to write the spoken reply")
    parser.add_argument("--gateway", default=DEFAULT_BASE_URL, help="chat-completions base URL")
    parser.add_argument("--model", default="local")
    args = parser.parse_args(argv)

    samples, rate = read_wav(args.input)
    if rate != SAMPLE_RATE:
        parser.error(f"expected {SAMPLE_RATE} Hz input, got {rate} Hz")

    pipeline = build_pipeline(base_url=args.gateway, model=args.model)
    turn = pipeline.run_turn(frames(samples, pipeline.vad.frame_size))
    if not turn.heard_speech:
        print("no speech in input", file=sys.stderr)
        return 1
    write_wav(args.output, turn.audio, turn.rate)
    print(f"heard: {turn.transcript}\nsaid:  {turn.reply}"
          f"{' (interrupted)' if turn.interrupted else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
