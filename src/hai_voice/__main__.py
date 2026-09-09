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

`python -m hai_voice --stream` is the fourth mode: `--transcribe`'s live sibling,
for a caller that wants the words *while they are still being spoken* rather than
after the file ends. PCM16 arrives on stdin instead of a WAV path — there is no
file to hold open while the caller is still recording into it — and one JSON
object per line goes to stdout as the hypothesis grows, ending in exactly one
final line at EOF. It loads the streaming decoder alone, same as `--transcribe`
loads the batch one, so no gateway and no TTS are needed here either.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from array import array

from .assembly import build_pipeline
from .audio import SAMPLE_RATE, frames, read_wav, write_wav
from .devices import DEFAULT_LATENCY_MS, Microphone, PipeWireSpeaker
from .engines.sherpa_onnx import load as load_streaming_transcriber
from .engines.whisper import load as load_transcriber
from .gateway import DEFAULT_BASE_URL
from .session import announce_partials, run_session

# 1024 samples = 64 ms at 16 kHz: small enough that a partial shows up quickly,
# large enough not to turn every read() into its own syscall.
STREAM_BLOCK_SAMPLES = 1024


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
    parser.add_argument(
        "--stream",
        action="store_true",
        help=(
            "read PCM16 mono 16 kHz off stdin and print one JSON line per event "
            "(ready/partial/final) as the transcript grows; no gateway, no reply"
        ),
    )
    parser.add_argument("--turns", type=int, default=None, help="--live: stop after N turns")
    parser.add_argument(
        "--latency-ms",
        type=int,
        default=DEFAULT_LATENCY_MS,
        help="--live: audio buffer; the floor on how late an interruption is noticed",
    )
    args = parser.parse_args(argv)

    if args.stream:
        if args.live or args.transcribe or args.input or args.output:
            parser.error("--stream reads PCM16 off stdin; it takes no file and not --live")
        return run_stream()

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


def stream_lines(transcriber, blocks):
    """The `--stream` protocol, decoupled from stdin/stdout so it can be driven by
    a scripted decoder in tests instead of a real model and a real pipe.

    `blocks` is only pulled from *after* the `ready` event is yielded, so a caller
    that prints each yielded line as it arrives gets `ready` out before the first
    read of `blocks` can block — which is the ordering the contract promises.
    """
    yield {"ready": True}
    for frame in blocks:
        partial = transcriber.accept_frame(frame)
        if partial is not None:
            yield {"partial": partial}
    # `finish()` is `None` for an utterance with no speech in it — "" is the true
    # answer there, same convention `--transcribe` uses for a silent recording.
    yield {"final": transcriber.finish() or ""}


def read_stdin_blocks(block_samples: int = STREAM_BLOCK_SAMPLES):
    """Fixed-size PCM16 frames off stdin as they arrive; EOF ends the utterance.

    The last read before EOF is usually shorter than a full block and is handed
    over as-is rather than padded or dropped — dropping it would lose whatever
    was still arriving when the caller closed the pipe.
    """
    block_bytes = block_samples * 2  # int16 mono
    stdin = sys.stdin.buffer
    while True:
        raw = stdin.read(block_bytes)
        if not raw:
            return
        frame = array("h")
        frame.frombytes(raw[: len(raw) - len(raw) % 2])  # drop a stray odd trailing byte
        yield frame


def run_stream() -> int:
    """`--stream`: PCM16 in over stdin, one JSON line out per event.

    The only engine that can answer a question before the utterance is over is
    the streaming one `--live`'s transcript strip already uses
    (`engines/sherpa_onnx.py`) — the batch `Transcriber` `--transcribe` loads
    only ever sees a whole recording, never a growing one.
    """
    try:
        transcriber = load_streaming_transcriber()
    except ImportError as error:
        print(str(error), file=sys.stderr)
        return 1

    for event in stream_lines(transcriber, read_stdin_blocks()):
        print(json.dumps(event), flush=True)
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
