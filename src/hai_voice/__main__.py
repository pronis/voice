"""`python -m hai_voice in.wav out.wav` — one turn, file in, file out.

The same entry point serves the review-day mic run: record a WAV, run this,
play the WAV back. No hardware is touched here.

`python -m hai_voice --live` is the other mode, and the only one that touches
audio hardware: it holds the microphone open and answers turn after turn through
the speaker, which is what makes barge-in something a person can actually do
rather than something the tests assert about. See README.md for the runbook.

`python -m hai_voice --transcribe in.wav` is the third mode: speech to text and
nothing else, for a caller that has audio and wants words back. It loads the
speech engine alone, so no gateway has to be answering and no TTS has to be
installed for a recording to become text.
"""

from __future__ import annotations

import argparse
import sys
import wave

from .assembly import build_pipeline
from .audio import SAMPLE_RATE, frames, read_wav, write_wav
from .devices import DEFAULT_LATENCY_MS, Microphone, PipeWireSpeaker
from .engines.whisper import load as load_transcriber
from .gateway import DEFAULT_BASE_URL
from .session import announce_partials, run_session


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hai-voice", description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", help="16-bit mono WAV to answer")
    parser.add_argument("output", nargs="?", help="where to write the spoken reply")
    parser.add_argument("--gateway", default=DEFAULT_BASE_URL, help="chat-completions base URL")
    parser.add_argument("--model", default="local")
    parser.add_argument(
        "--live",
        action="store_true",
        help="hold the microphone and answer turns until interrupted (opens audio hardware)",
    )
    parser.add_argument(
        "--transcribe",
        metavar="WAV",
        help="print the transcript of one 16-bit mono 16 kHz WAV and exit; no gateway, no reply",
    )
    parser.add_argument("--turns", type=int, default=None, help="--live: stop after N turns")
    parser.add_argument(
        "--latency-ms",
        type=int,
        default=DEFAULT_LATENCY_MS,
        help="--live: audio buffer; the floor on how late an interruption is noticed",
    )
    args = parser.parse_args(argv)

    if args.transcribe:
        if args.live or args.input or args.output:
            parser.error("--transcribe reads one file; it takes no other file and not --live")
        return run_transcribe(args)

    if args.live:
        if args.input or args.output:
            parser.error("--live answers the microphone; it takes no input or output file")
        return run_live(args)

    if not args.input or not args.output:
        parser.error("an input and an output WAV are required without --live")
    return run_file(args, parser)


def run_file(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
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


def run_transcribe(args: argparse.Namespace) -> int:
    """One WAV in, its transcript on stdout — the mode another process spawns.

    A bad file exits non-zero instead of raising, because the caller is a gateway
    reading two pipes, not a person reading a traceback. Silence is not a failure:
    an empty transcript is the true answer for a recording nobody spoke into, and
    the caller can tell it from an error by the exit code.
    """
    try:
        samples, rate = read_wav(args.transcribe)
    except (OSError, wave.Error) as error:
        print(f"{args.transcribe}: {error}", file=sys.stderr)
        return 1
    except ValueError as error:  # read_wav's own rejection already names the file
        print(error, file=sys.stderr)
        return 1

    if rate != SAMPLE_RATE:
        print(f"{args.transcribe}: expected {SAMPLE_RATE} Hz input, got {rate} Hz", file=sys.stderr)
        return 1

    print(load_transcriber().transcribe(samples, rate))
    return 0


def run_live(args: argparse.Namespace) -> int:
    """Answer the microphone until it stops or `--turns` are done.

    The live transcript is on here and off everywhere else: this is the one mode
    with somebody watching, and a partial is worth nothing after the fact.
    """
    with PipeWireSpeaker(latency_ms=args.latency_ms) as speaker:
        pipeline = build_pipeline(
            base_url=args.gateway, model=args.model, live_transcript=True, speaker=speaker
        )
        announce_partials(pipeline, show_partial)
        print("listening — ctrl-c to stop", file=sys.stderr)
        answered = 0
        try:
            with Microphone(pipeline.vad.frame_size, latency_ms=args.latency_ms) as microphone:
                for turn in run_session(pipeline, microphone.frames(), limit=args.turns):
                    answered += 1
                    report(turn)
        except KeyboardInterrupt:
            print("", file=sys.stderr)
    return 0 if answered else 1


def show_partial(text: str) -> None:
    """Redraw the line in place: a partial replaces what it revised, never appends.

    Padded to clear the previous line because a revision can be shorter on screen
    than what it replaced, and stderr so a piped stdout stays the turns alone.
    """
    print(f"\r  {text:<72.72}", end="", file=sys.stderr, flush=True)


def report(turn) -> None:
    print("\r" + " " * 74, end="\r", file=sys.stderr)
    print(f"heard: {turn.transcript}\nsaid:  {turn.reply}"
          f"{' (interrupted)' if turn.interrupted else ''}")
    if turn.interruption:
        print(f"  you talked over it with: {turn.interruption}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
