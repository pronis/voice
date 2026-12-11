"""The microphone and the speaker, as PipeWire processes.

Two decisions worth knowing before reading the code.

**Why subprocesses and not a binding.** This package declares no dependencies at
all, on purpose: the engines are lazily imported so the tests, the gate and
`--help` run on a machine with none of them installed. A PortAudio binding would
be the first thing to break that, for a job the box already does — `parec` and
`pacat` ship with the PulseAudio compatibility layer PipeWire runs here, and
`--raw` hands over exactly the mono PCM16 the pipeline speaks, at the rate asked
for, with no header to parse and no resampling on the way in.

**Why almost nothing here is testable.** Opening the microphone or the speaker on
a developer's machine is not something a test suite may do. So the process
boundary is kept as thin as it can be and every decision lives above it in
`pcm16_frames`, `record_command` and `play_command`, which are pure and are what
the tests drive. What is left unproven is the part no test could prove anyway:
that these two commands are the right commands. That is a runbook step, and
README.md carries it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import tempfile
import time
from array import array
from collections.abc import Iterator, Sequence

from .audio import SAMPLE_RATE, Pcm16

logger = logging.getLogger(__name__)

#: How much audio the server is asked to buffer. This is the barge-in knob: it is
#: the floor on how late an interruption can be noticed, and the ceiling on how
#: little the machine can be doing before the audio breaks up. 50 ms is a starting
#: point on this box, not a measurement — turn it up if playback stutters.
DEFAULT_LATENCY_MS = 50

BYTES_PER_SAMPLE = 2


def record_command(
    rate: int = SAMPLE_RATE, latency_ms: int = DEFAULT_LATENCY_MS, device: str | None = None
) -> list[str]:
    """`parec` reading mono PCM16 at `rate` to stdout, with no WAV header.

    `device` pins the stream to one source; without it PipeWire links the default,
    which is a Bluetooth headset's mic whenever one is connected.
    """
    command = [
        "parec",
        "--raw",
        "--format=s16le",
        f"--rate={rate}",
        "--channels=1",
        f"--latency-msec={latency_ms}",
    ]
    return [*command, f"--device={device}"] if device else command


def list_sources(kind: str = "sources") -> list[dict]:
    """`pactl -f json list <kind>`; empty when `pactl` is missing or fails."""
    try:
        done = subprocess.run(
            ["pactl", "-f", "json", "list", kind], capture_output=True, text=True, timeout=5
        )
        return json.loads(done.stdout) if done.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return []


def _wired_first(nodes: list[dict]) -> str | None:
    """The first hardware node that is not Bluetooth, the laptop's own before a USB one.

    A virtual node (EasyEffects, a combined sink, a noise filter) has no `device.api` and
    passes audio to or from whatever it follows, a headset included.
    """
    wired = [n for n in nodes if n["properties"].get("device.api") not in (None, "bluez5")]
    wired.sort(key=lambda n: n["properties"].get("device.form_factor") != "internal")
    return wired[0]["name"] if wired else None


def pick_source(sources: list[dict], override: str | None = None) -> str | None:
    """The microphone an always-on listener records from, by node name.

    Never a Bluetooth headset unless the owner names it: WirePlumber switches a
    headset from A2DP to HFP when a recording links to its mic, and whatever was
    playing through it stops. A stream pinned elsewhere never triggers the switch.
    An override that is not plugged in falls back rather than leaving the box deaf.
    """
    mics = [s for s in sources if s.get("properties", {}).get("media.class") == "Audio/Source"
            and s.get("name") != CLEAN_SOURCE]
    if override in {s["name"] for s in mics}:
        return override
    # The laptop's own mic first: a USB device plugged in for a call is not the room.
    return _wired_first(mics)


def pick_reference(sinks: list[dict]) -> str | None:
    """The output whose monitor is the echo reference, by node name: never a Bluetooth one.

    A monitor stream keeps its sink running, so one on a headset holds an A2DP stream of
    silence open to it for as long as the listener runs; a multipoint headset then gives
    the laptop the audio and stops what the owner's phone plays (2026-11-23, omarchy).
    """
    outputs = [s for s in sinks if s.get("properties", {}).get("media.class") == "Audio/Sink"]
    return _wired_first(outputs)


#: The cleaned copy of the chosen mic that `CleanedSource` publishes.
CLEAN_SOURCE = "pronis_wake_clean"
#: How long `CleanedSource` waits for its node before recording the raw mic instead.
CLEAN_READY_S = 5.0


def cleaner_config(device: str, reference: str) -> str:
    """A `pipewire -c` config running WebRTC's noise suppression, gain control and echo
    cancellation on `device` against `reference`'s monitor, published as `CLEAN_SOURCE`.

    The page spotter this replaced got all three from the browser (`getUserMedia`'s
    defaults); raw `parec` gets none. Measured 2026-11-19 on omarchy: the internal
    mic's floor drops from RMS 329 to 33, and a synthetic "hey jarvis" at mic level
    on that floor fired 9 times in 24 cleaned against 3 raw.

    `monitor.mode` takes the echo reference from a sink's monitor instead of creating a
    sink, so nothing new appears among the outputs. Neither stream follows the default:
    the capture could land on a headset's mic (the switch to HFP `pick_source` avoids),
    the reference on a headset's output (the held stream `pick_reference` avoids). A
    voice played through a headset leaves no echo in the room to cancel.
    """
    target = json.dumps(device)
    sink = json.dumps(reference)
    return f"""context.modules = [
  {{ name = libpipewire-module-protocol-native }}
  {{ name = libpipewire-module-client-node }}
  {{ name = libpipewire-module-adapter }}
  {{ name = libpipewire-module-echo-cancel
    args = {{
      library.name = aec/libspa-aec-webrtc
      monitor.mode = true
      aec.args = {{
        webrtc.noise_suppression = true
        webrtc.gain_control = true
        webrtc.extended_filter = false
      }}
      capture.props = {{
        node.name = "pronis_wake_capture"
        target.object = {target}
        node.dont-fallback = true
        node.dont-reconnect = true
      }}
      sink.props = {{
        node.name = "pronis_wake_reference"
        target.object = {sink}
        node.dont-fallback = true
        node.dont-reconnect = true
      }}
      source.props = {{
        node.name = "{CLEAN_SOURCE}"
        node.description = "Pronis wake word (cleaned)"
        priority.session = 0
        priority.driver = 0
      }}
    }}
  }}
]
"""


class CleanedSource:
    """`device` through `cleaner_config`, for as long as the `with` block runs; entering
    gives the node name to record from. The raw `device` when the cleaner cannot start
    or has no wired output to reference, since the raw mic still hears, only less well."""

    def __init__(self, device: str, ready_s: float = CLEAN_READY_S) -> None:
        self.device = device
        self.ready_s = ready_s
        self._process: subprocess.Popen | None = None
        self._config: str | None = None

    def __enter__(self) -> str:
        reference = pick_reference(list_sources("sinks"))
        if reference is None:
            logger.warning("no wired output for the echo reference, recording the raw mic")
            return self.device
        runtime = os.environ.get("XDG_RUNTIME_DIR") or None
        with tempfile.NamedTemporaryFile(
            "w", prefix="pronis-wake-", suffix=".conf", dir=runtime, delete=False
        ) as config:
            config.write(cleaner_config(self.device, reference))
        self._config = config.name
        try:
            self._process = subprocess.Popen(
                ["pipewire", "-c", self._config],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError as error:
            logger.warning("no noise suppression, recording the raw mic: %s", error)
            return self.device
        deadline = time.monotonic() + self.ready_s
        while time.monotonic() < deadline and self._process.poll() is None:
            if any(s.get("name") == CLEAN_SOURCE for s in list_sources()):
                return CLEAN_SOURCE
            time.sleep(0.1)
        logger.warning("the noise suppressor did not start, recording the raw mic")
        self.close()
        return self.device

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._process is not None:
            self._process.terminate()
            self._process.wait()
            self._process = None
        if self._config is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._config)
            self._config = None


def play_command(rate: int, latency_ms: int = DEFAULT_LATENCY_MS) -> list[str]:
    """`pacat` writing mono PCM16 at `rate` from stdin.

    The rate is the synthesizer's, not the turn's — a reply is heard at the rate it
    was generated at rather than through the pipeline's nearest-neighbour resampler.
    """
    return [
        "pacat",
        "--raw",
        "--format=s16le",
        f"--rate={rate}",
        "--channels=1",
        f"--latency-msec={latency_ms}",
    ]


def pcm16_frames(stream, frame_size: int) -> Iterator[Pcm16]:
    """Whole frames of mono PCM16 off a byte stream, until it ends.

    Whole frames only, like `audio.frames`: a VAD with a fixed window cannot use a
    short tail, so a partial frame at the end of the stream is dropped rather than
    padded into silence the VAD would have to interpret.

    `read` on a pipe returns the full count unless the far end has closed, so this
    blocks for exactly as long as the audio takes to arrive. That is what keeps the
    turn loop honest: reading a span of microphone input costs the same wall-clock
    time as the span of reply the loop just handed to the speaker.
    """
    want = frame_size * BYTES_PER_SAMPLE
    while True:
        block = stream.read(want)
        if block is None or len(block) < want:
            return
        frame = array("h")
        # s16le is the native order on every machine this runs on; `frombytes` is
        # native-order, so a big-endian port would have to byteswap here.
        frame.frombytes(block)
        yield frame


class Microphone:
    """One input (the default unless `device` names one), as an endless iterator of frames.

    One instance is opened per session and its `frames()` iterator is handed to
    every turn, because the microphone does not stop between them: a fresh iterator
    per turn would drop whatever was said while the previous turn was finishing.
    """

    def __init__(
        self,
        frame_size: int,
        rate: int = SAMPLE_RATE,
        latency_ms: int = DEFAULT_LATENCY_MS,
        device: str | None = None,
    ) -> None:
        self.frame_size = frame_size
        self.rate = rate
        self._command = record_command(rate, latency_ms, device)
        self._process: subprocess.Popen | None = None

    def __enter__(self) -> Microphone:
        self._process = subprocess.Popen(
            self._command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def frames(self) -> Iterator[Pcm16]:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("the microphone is only open inside its `with` block")
        yield from pcm16_frames(self._process.stdout, self.frame_size)
        # Falling out means the stream ended, which for a microphone means `parec`
        # died. Reported rather than swallowed: silently returning no frames looks
        # exactly like a room nobody spoke in, and that is a bad hour to debug.
        raise RuntimeError(f"the microphone stopped: {self._stderr()}")

    def _stderr(self) -> str:
        if self._process is None or self._process.stderr is None:
            return "no error output"
        return self._process.stderr.read().decode("utf-8", "replace").strip() or "no error output"

    def close(self) -> None:
        if self._process is None:
            return
        self._process.terminate()
        self._process.wait()
        self._process = None


class PipeWireSpeaker:
    """The default output, one `pacat` per stretch of uninterrupted speech.

    The process is opened on the first chunk rather than up front, because its rate
    has to be the synthesizer's and nothing knows that until a chunk arrives.
    """

    def __init__(self, latency_ms: int = DEFAULT_LATENCY_MS) -> None:
        self.latency_ms = latency_ms
        self._process: subprocess.Popen | None = None
        self._rate: int | None = None

    def __enter__(self) -> PipeWireSpeaker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def play(self, samples: Sequence[int], rate: int) -> None:
        if self._process is None or self._rate != rate:
            self._open(rate)
        assert self._process is not None and self._process.stdin is not None
        # ponytail: a write blocks once the pipe is full, which is roughly two seconds
        # of buffered reply. Chunks are far shorter than that, so it does not happen
        # here; a synthesizer that emitted seconds at a time would need a writer thread.
        try:
            self._process.stdin.write(array("h", samples).tobytes())
            self._process.stdin.flush()
        except BrokenPipeError:
            # `stop` kills the process, and a chunk already in flight lands here. The
            # reply was interrupted on purpose, so this is the expected way it ends.
            self.stop()

    def stop(self) -> None:
        """Kill the process, which is the only way to drop audio already buffered.

        Closing stdin would let it drain instead — the reply would keep talking over
        the person who interrupted it, which is the whole thing being avoided.
        """
        self.close()

    def drain(self) -> None:
        """Let what is already buffered finish playing — the opposite of `stop`.

        `play` returns as soon as the samples are in the pipe, so a caller that
        has handed over the last chunk of a reply and exits cuts off however much
        of it the server had not played yet. This waits that out instead.
        """
        if self._process is None:
            return
        process, self._process, self._rate = self._process, None, None
        if process.stdin is not None:
            with contextlib.suppress(BrokenPipeError):
                process.stdin.close()
        process.wait()

    def _open(self, rate: int) -> None:
        self.close()
        self._process = subprocess.Popen(
            play_command(rate, self.latency_ms), stdin=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self._rate = rate

    def close(self) -> None:
        if self._process is None:
            return
        process, self._process, self._rate = self._process, None, None
        # Terminate before closing stdin, never after: closing a pipe the process has
        # stopped draining blocks, and this is the call barge-in needs to be instant.
        process.terminate()
        process.wait()
        if process.stdin is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
