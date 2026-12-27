"""The always-on wake word: "hey jarvis" heard in the room becomes one spoken question
to surface, whether or not any page is open.

It used to run in the cockpit page, which stopped listening when the page was hidden
and recorded from the default source: with a Bluetooth headset connected that is the
headset's mic, and WirePlumber then switches the headset from A2DP to HFP and whatever
was playing through it pauses. Here `parec` is pinned to `devices.pick_source`'s
choice, which is never a headset unless the owner names one.

The contract with surface, which this reaches over its socket and never imports:

- the owner's quiet seconds are the `wake` key of its settings file
  (`$XDG_STATE_HOME/pronis/surface/model.json`, written atomically by `wake.set`);
  "" or "0" is off, and off closes the microphone and gives the models' memory back;
- the phrase is its `wake_phrase` key, "" (or absent) for `DEFAULT_PHRASE`; a change
  rebuilds the spotter at the next look, no restart;
- the utterance goes out as its `voice` frames, the first (empty) the moment the phrase
  fires and the rest as they are heard, the first carrying `wake: true` so the owner's
  pages show the words as they grow, the `end` carrying `ask: true`, so the gateway
  transcribes it and asks it in the live talk; the reply is its to speak;
- it signs in with the cockpit's token, as the global hotkey (`--voice-toggle`) does.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import pathlib
import sys
import time
from array import array
from collections.abc import Callable, Iterable, Iterator, Sequence

from .audio import SAMPLE_RATE

logger = logging.getLogger(__name__)

GATEWAY = "ws://127.0.0.1:18700"
#: Samples per `voice` frame: a quarter second, the size of a page's capture block.
CHUNK = 4096
#: How long the gateway may take to transcribe before the utterance is given up.
TRANSCRIPT_TIMEOUT_S = 60
#: Seconds between looks at the settings file and the devices while the word is off.
POLL_S = 2


def settings_file() -> pathlib.Path:
    base = pathlib.Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser()
    return base / "pronis" / "surface" / "model.json"


def _settings(path: pathlib.Path) -> dict:
    """The settings object, {} when there is none yet.

    A file that is there and unreadable raises: read as off, a corrupt settings file
    would silently deafen the box.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def quiet_seconds(path: pathlib.Path) -> int:
    """The owner's quiet seconds, 0 when the wake word is off or was never set."""
    pick = _settings(path).get("wake", "")
    return int(pick) if isinstance(pick, str) and pick.isdigit() else 0


def wake_phrase(path: pathlib.Path) -> str:
    """The owner's wake phrase, `DEFAULT_PHRASE` when none was set."""
    from .engines.sherpa_kws import DEFAULT_PHRASE

    pick = _settings(path).get("wake_phrase", "")
    return pick.strip() if isinstance(pick, str) and pick.strip() else DEFAULT_PHRASE


def cockpit_token(config: pathlib.Path | None = None) -> str:
    """The cockpit's token, or the pre-migration shared one (surface `shared.py`)."""
    config = config or pathlib.Path("~/.config/pronis").expanduser()
    own = config / "tokens" / "cockpit"
    return (own if own.is_file() else config / "token").read_text(encoding="utf-8").strip()


def until_changed(
    frames: Iterable[Sequence[int]], path: pathlib.Path, every: int
) -> Iterator[Sequence[int]]:
    """`frames` until the settings file changes, looked at once per `every` frames.

    Ending the stream is how a new choice reaches the listener: `hear` returns as if
    the room went quiet, and the service reads the file again.
    """

    def stamp() -> int | None:
        try:
            return path.stat().st_mtime_ns
        except FileNotFoundError:
            return None

    first = stamp()
    for index, frame in enumerate(frames):
        if index % every == 0 and stamp() != first:
            return
        yield frame


class GatewayAsk:
    """The pipeline's live and batch transcriber, answered by surface: one spoken
    question per wake, its transcript back.

    The socket opens when the phrase fires (`woke`), so every page and the orb show
    listening while the owner speaks, and each heard frame goes out as it is captured,
    so the gateway's streaming transcriber is done when the owner is. `transcribe` only ends the
    utterance. A wake nobody spoke after is dropped by closing the socket, which the
    gateway takes as a recording abandoned. The turn it starts outlives the socket.
    """

    def __init__(self, connect: Callable, rate: int = SAMPLE_RATE) -> None:
        self.connect = connect
        self.rate = rate
        self.ws = None

    def woke(self, awake: bool) -> None:
        # Without these a wake nobody spoke after left no trace, and a phrase the
        # spotter missed looked the same as one whose light never reached a page.
        if awake:
            logger.info("heard the phrase")
        elif self.ws is not None:
            logger.info("nobody spoke after the phrase")
        self.close()
        if awake:
            self.ws = self.connect()
            # Opens the utterance at the phrase, not at the first word; `wake` has the
            # gateway show its partials in the owner's pages, as this has no box of its own.
            self._send(b"", wake=True)

    def accept_frame(self, frame: Sequence[int]) -> None:
        if self.ws is not None:
            self._send(array("h", frame).tobytes())

    def reset(self) -> None:
        """Nothing to forget: each wake opens its own utterance."""

    def finish(self) -> None:
        """The partials are the gateway's to show, not the pipeline's."""

    def close(self) -> None:
        ws, self.ws = self.ws, None
        if ws is not None:
            ws.close()

    def transcribe(self, samples: Sequence[int], rate: int) -> str:
        if self.ws is None:
            # Not opened by a wake: the whole utterance goes now.
            self.ws = self.connect()
            pcm = array("h", samples).tobytes()
            for start in range(0, len(pcm), CHUNK * 2):
                self._send(pcm[start : start + CHUNK * 2])
        ws, self.ws = self.ws, None
        with ws:
            ws.send(json.dumps({"type": "voice", "end": True, "ask": True}))
            deadline = time.monotonic() + TRANSCRIPT_TIMEOUT_S
            while (left := deadline - time.monotonic()) > 0:
                event = json.loads(ws.recv(timeout=left))
                if event.get("name") == "voice.transcript":
                    value = event.get("value") or {}
                    if "error" in value:
                        logger.warning("the gateway could not transcribe: %s", value["error"])
                    return str(value.get("text") or "")
                if event.get("name") == "refused":
                    logger.warning("the gateway refused the question: %s", event.get("value"))
                    return ""
        raise TimeoutError(f"no transcript within {TRANSCRIPT_TIMEOUT_S}s")

    def _send(self, pcm: bytes, **extra) -> None:
        chunk = base64.b64encode(pcm).decode()
        self.ws.send(json.dumps({"type": "voice", "rate": self.rate, "chunk": chunk, **extra}))


def serve(phrase_override: str | None, threshold: float, source_override: str | None = None) -> int:
    """Listen until stopped. Engines load once, the spotter again when the phrase changes;
    the microphone opens only while on. `phrase_override` (`--wake`) beats the setting."""
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect

    from .assembly import wake_word
    from .devices import CleanedSource, Microphone, list_sources, pick_source
    from .engines import silero
    from .pipeline import VoicePipeline

    token = cockpit_token()
    path = settings_file()
    phrase, spotter = "", None
    ask = GatewayAsk(
        lambda: connect(GATEWAY, additional_headers={"x-pronis-token": token}, max_size=None)
    )
    while True:
        quiet = quiet_seconds(path)
        if not quiet and spotter is not None:
            # torch and the models never leave a running process (307 MB held after "off",
            # omarchy 2026-12-27), so it starts over in place: same pid, nothing loaded.
            logger.info("switched off, starting over to free the models")
            os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
        device = pick_source(list_sources(), source_override) if quiet else None
        if not device:
            if quiet:
                logger.warning("no microphone that is not a Bluetooth headset; waiting")
            time.sleep(POLL_S)
            continue
        wanted = phrase_override or wake_phrase(path)
        if wanted != phrase:
            phrase, spotter = wanted, wake_word(wanted, threshold)
        # The owner's quiet seconds end the utterance, and nobody speaking for as long
        # after the phrase ends the wake: the cockpit's spotter worked the same way.
        vad = silero.load(SAMPLE_RATE, min_silence_ms=quiet * 1000)
        pipeline = VoicePipeline(
            vad=vad,
            transcriber=ask,
            chat=None,
            synthesizer=None,
            wake_word=spotter,
            streaming_transcriber=ask,
            wake_timeout_frames=quiet * SAMPLE_RATE // vad.frame_size,
            on_wake=ask.woke,
        )
        logger.info("listening for %r on %s, %ds of quiet ends a question", phrase, device, quiet)
        # shortcut: the device is chosen when the microphone opens, so a mic plugged in
        # later is picked at the next setting change or restart; watch `pactl subscribe`
        # if that matters.
        try:
            with CleanedSource(device) as source, Microphone(
                vad.frame_size, device=source
            ) as microphone:
                frames = until_changed(microphone.frames(), path, SAMPLE_RATE // vad.frame_size)
                while (turn := pipeline.hear(iter(frames))).heard_speech:
                    logger.info("asked (%d characters)", len(turn.transcript))
        except RuntimeError as error:
            # parec died: the device went away. Choose again rather than exit.
            logger.warning("%s", error)
            time.sleep(POLL_S)
        except (OSError, TimeoutError, WebSocketException) as error:
            # The gateway is down or did not answer: this question is lost, the next is not.
            logger.warning("could not ask surface: %s", error)
        finally:
            ask.close()  # a setting change mid-wake leaves no utterance open
