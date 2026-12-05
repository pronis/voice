"""`python -m pronis_voice in.wav out.wav` — one turn, file in, file out.

The same entry point serves the review-day mic run: record a WAV, run this,
play the WAV back. No hardware is touched here.

`python -m pronis_voice --live` is the other mode, and the only one that touches
audio hardware: it holds the microphone open and answers turn after turn through
the speaker, which is what makes barge-in something a person can actually do
rather than something the tests assert about. See README.md for the runbook.

`python -m pronis_voice --transcribe in.wav` is the third mode: speech to text and
nothing else, for a caller that has audio and wants words back. It loads the
speech engine alone, so no gateway has to be answering and no TTS has to be
installed for a recording to become text.

`python -m pronis_voice --speak` is the fifth mode, and the reply half of
`--transcribe`: one JSON object per line on stdin, `{"text": "..."}` to say
something and `{"stop": true}` to cut off whatever is being said or queued right now, with
`{"ready": true}` and one `{"spoke": "..."}` or `{"stopped": "..."}` per line
coming back. Long-lived on purpose — the synthesizer is loaded once and every
later reply is spoken without paying for it again — which is also why stopping is
a message rather than killing the process.

`python -m pronis_voice --stream` is the fourth mode: `--transcribe`'s live sibling,
for a caller that wants the words *while they are still being spoken* rather than
after the file ends. PCM16 arrives on stdin instead of a WAV path — there is no
file to hold open while the caller is still recording into it — and one JSON
object per line goes to stdout as the hypothesis grows, ending in exactly one
final line at EOF. It loads the streaming decoder alone, same as `--transcribe`
loads the batch one, so no gateway and no TTS are needed here either.

`python -m pronis_voice --dictate` is the sixth mode: it holds the microphone, waits
for the wake phrase ("hey jarvis" unless `--wake` names another), transcribes the
one utterance that follows and prints it as a JSON line, then waits again. No
gateway and no TTS; the wake word is sherpa-onnx's keyword spotter.

`python -m pronis_voice --wake-service` is the seventh: `--dictate` run as the box's
always-on wake word (`hai-wake.service`). It records from a microphone that is not a
Bluetooth headset, follows the owner's hai-surface setting, and hands each utterance
to hai-surface as a spoken question (`wake_service.py`).
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import signal
import sys
import threading
import wave
from array import array

from .assembly import build_listener, build_pipeline
from .audio import SAMPLE_RATE, frames, read_wav, write_wav
from .devices import DEFAULT_LATENCY_MS, Microphone, PipeWireSpeaker
from .engines.kokoro import DEFAULT_VOICE
from .engines.kokoro import load as load_synthesizer
from .engines.sherpa_kws import DEFAULT_PHRASE, DEFAULT_THRESHOLD
from .engines.sherpa_onnx import load as load_streaming_transcriber
from .engines.whisper import load as load_transcriber
from .gateway import DEFAULT_BASE_URL
from .session import announce_partials, run_session
from .wake_service import serve

# 1024 samples = 64 ms at 16 kHz: small enough that a partial shows up quickly,
# large enough not to turn every read() into its own syscall.
STREAM_BLOCK_SAMPLES = 1024


def main(argv: list[str] | None = None) -> int:
    if (sys.argv[1:] if argv is None else argv)[:1] == ["serve-transcribe"]:
        from .transcribe_server import main as serve_transcribe

        return serve_transcribe(["serve-transcribe"])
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
    parser.add_argument(
        "--speak",
        action="store_true",
        help=(
            "read {\"text\": ...} / {\"stop\": true} JSON lines off stdin and say them "
            "through the speaker; no gateway, no microphone"
        ),
    )
    parser.add_argument(
        "--dictate",
        action="store_true",
        help=(
            "hold the microphone; after each wake phrase print the next utterance's "
            "transcript as a JSON line (opens audio hardware); no gateway, no reply"
        ),
    )
    parser.add_argument(
        "--wake-service",
        action="store_true",
        help=(
            "the always-on wake word: each utterance after the phrase goes to hai-surface "
            "as a spoken question; on and off with its setting (opens audio hardware)"
        ),
    )
    parser.add_argument(
        "--source",
        metavar="NODE",
        default=None,
        help="--wake-service: record from this PipeWire source, Bluetooth included",
    )
    parser.add_argument(
        "--wake",
        metavar="PHRASE",
        default=None,
        help=f"--dictate/--live/--wake-service: the wake phrase (--dictate default "
        f"{DEFAULT_PHRASE!r}; --live default none, answers every voice; --wake-service "
        "default the cockpit's setting)",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="--dictate/--live: higher fires less often, on false wakes raise it",
    )
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="--speak/--live: the TTS voice")
    parser.add_argument("--turns", type=int, default=None, help="--live/--dictate: stop after N")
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

    if args.speak:
        if args.live or args.input or args.output:
            parser.error("--speak reads text off stdin; it takes no file and not --live")
        return run_speak(args)

    if args.wake_service:
        if args.live or args.dictate or args.input or args.output:
            parser.error("--wake-service holds the microphone; it takes no file and no other mode")
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        return serve(args.wake, args.wake_threshold, args.source)

    if args.dictate:
        if args.live or args.input or args.output:
            parser.error("--dictate holds the microphone; it takes no file and not --live")
        return run_dictate(args)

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


def speak_lines(synthesizer, speaker, lines, stopped=None, more=None):
    """The `--speak` protocol, decoupled from stdin/stdout and from the real speaker.

    `lines` yields the decoded JSON objects; `stopped()` answers whether the reply
    being spoken right now has been cut off, which is a different thread's news in
    the real thing and a scripted answer in a test. Checked between chunks because
    that is the only place it can be: the synthesizer yields a phrase at a time and
    `Speaker.stop` is what drops what is already buffered.

    `more()` answers whether the next line is already waiting. If it is, the line
    just written is not drained: the next one is synthesized while the pipe still
    plays this one, so a reply runs on without a pause per sentence. Its "spoke"
    then means handed to the player, not yet heard; the last line of a run drains.
    """
    yield {"ready": True}
    stopped = stopped or (lambda: False)
    more = more or (lambda: False)
    for message in lines:
        if message.get("stop"):
            # The stop itself is not answered: the line it interrupted reports it,
            # and a stop arriving with nothing being said is not an error.
            continue
        text = str(message.get("text") or "").strip()
        if not text:
            continue
        cut = False
        for chunk in synthesizer.stream(text):
            if stopped():
                cut = True
                break
            speaker.play(chunk.samples, chunk.rate)
            # Checked again after the write, not only before it: a stop landing
            # while this chunk was being handed over has already killed the
            # player, and `play` opens a new one for whatever it is given —
            # so without this the barge-in is followed by one more phrase.
            if stopped():
                cut = True
                speaker.stop()
                break
        if cut:
            yield {"stopped": text}
            continue
        # Nothing is spoken until this returns: `play` only fills the server's
        # buffer, so without the drain the tail of every reply would be cut by
        # whatever came next.
        if not more():
            speaker.drain()
        yield {"spoke": text}


def read_stdin_messages():
    """One decoded JSON object per line of stdin; a line that is not JSON is dropped."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            print(f"not JSON, dropped: {line[:80]}", file=sys.stderr)
            continue
        if isinstance(message, dict):
            yield message


def run_speak(args: argparse.Namespace) -> int:
    """`--speak`: JSON lines in over stdin, the reply out through the speaker.

    A stop has to be read while a reply is being spoken, so stdin is read on its
    own thread and the main thread does the speaking. The speaker is killed from
    that reader thread, which is what makes a barge-in instant rather than
    something that waits for the current phrase to finish.
    """
    try:
        synthesizer = load_synthesizer(voice=args.voice)
    except ImportError as error:
        print(str(error), file=sys.stderr)
        return 1

    incoming: queue.Queue = queue.Queue()
    # Each stop starts a new generation. A line read before it is cut: the one
    # playing and every one queued behind it, which a caller sending ahead has.
    stops = [0]
    playing = [0]

    with PipeWireSpeaker(latency_ms=args.latency_ms) as speaker:
        def reader() -> None:
            for message in read_stdin_messages():
                if message.get("stop"):
                    stops[0] += 1
                    speaker.stop()
                    continue
                incoming.put((stops[0], message))
            incoming.put(None)

        def hang_up(*_: object) -> None:
            # The speaker is a child process of its own: without this it keeps
            # playing the buffered reply after this process is gone.
            stops[0] += 1
            speaker.stop()
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, hang_up)
        signal.signal(signal.SIGINT, hang_up)
        threading.Thread(target=reader, daemon=True).start()

        def queued():
            while True:
                item = incoming.get()
                if item is None:
                    return
                # A reply that arrives after a stop is a new one, not the cut one.
                playing[0], message = item
                yield message

        def stopped() -> bool:
            return playing[0] != stops[0]

        def more() -> bool:
            return not incoming.empty()

        try:
            for event in speak_lines(synthesizer, speaker, queued(), stopped, more):
                print(json.dumps(event), flush=True)
        except SystemExit:
            return 0
    return 0


def run_live(args: argparse.Namespace) -> int:
    """Answer the microphone until it stops or `--turns` are done.

    The live transcript is on here and off everywhere else: this is the one mode
    with somebody watching, and a partial is worth nothing after the fact.
    """
    with PipeWireSpeaker(latency_ms=args.latency_ms) as speaker:
        pipeline = build_pipeline(
            base_url=args.gateway,
            model=args.model,
            live_transcript=True,
            speaker=speaker,
            wake_phrase=args.wake,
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


def dictate_lines(pipeline, frames, limit: int | None = None):
    """The `--dictate` protocol: `{"ready": true}`, then one `{"heard": ...}` per
    utterance after a wake phrase. Decoupled from the microphone so tests drive it
    with scripted frames; ends when the frames do or after `limit` utterances.
    """
    yield {"ready": True}
    stream = iter(frames)
    heard = 0
    while limit is None or heard < limit:
        turn = pipeline.hear(stream)
        if not turn.heard_speech:
            return
        heard += 1
        yield {"heard": turn.transcript}


class AnnouncedWake:
    """Says on stderr when the wake phrase fired, so a miss by the VAD after it can
    be told from a wake word that never heard you."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def reset(self) -> None:
        self.inner.reset()

    def detect(self, frame) -> bool:
        fired = self.inner.detect(frame)
        if fired:
            print("awake — speak", file=sys.stderr, flush=True)
        return fired


def run_dictate(args: argparse.Namespace) -> int:
    pipeline = build_listener(phrase=args.wake or DEFAULT_PHRASE, threshold=args.wake_threshold)
    pipeline.wake_word = AnnouncedWake(pipeline.wake_word)
    print(f"say {args.wake or DEFAULT_PHRASE!r} — ctrl-c to stop", file=sys.stderr)
    try:
        with Microphone(pipeline.vad.frame_size, latency_ms=args.latency_ms) as microphone:
            for event in dictate_lines(pipeline, microphone.frames(), limit=args.turns):
                print(json.dumps(event), flush=True)
    except KeyboardInterrupt:
        print("", file=sys.stderr)
    return 0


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
