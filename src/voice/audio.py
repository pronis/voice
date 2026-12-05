"""Mono PCM16 audio helpers.

The transport is a WAV file at both ends, so the sidecar is testable with no
audio hardware. Everything here is stdlib: numpy stays an engine's own problem.
"""

from __future__ import annotations

import io
import wave
from array import array
from collections.abc import Iterator, Sequence
from typing import BinaryIO

SAMPLE_RATE = 16_000

Pcm16 = array  # array("h"), mono


def empty_pcm16() -> Pcm16:
    return array("h")


def read_wav(path: str | BinaryIO) -> tuple[Pcm16, int]:
    """Read a mono 16-bit WAV. Stereo is downmixed; other widths are rejected."""
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {wav.getsampwidth() * 8}-bit")
        rate = wav.getframerate()
        channels = wav.getnchannels()
        samples = array("h")
        samples.frombytes(wav.readframes(wav.getnframes()))
    if channels > 1:
        samples = array("h", (sum(samples[i : i + channels]) // channels
                              for i in range(0, len(samples), channels)))
    return samples, rate


def write_wav(path: str, samples: Sequence[int], rate: int = SAMPLE_RATE) -> None:
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array("h", samples).tobytes())


def wav_bytes(samples: Sequence[int], rate: int = SAMPLE_RATE) -> bytes:
    """The same WAV, in memory — what an engine that wants a file object gets."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array("h", samples).tobytes())
    return buffer.getvalue()


def frames(samples: Sequence[int], frame_size: int) -> Iterator[Pcm16]:
    """Whole frames only — a VAD with a fixed window cannot use the short tail."""
    for start in range(0, len(samples) - frame_size + 1, frame_size):
        yield array("h", samples[start : start + frame_size])


def to_float(samples: Sequence[int]) -> list[float]:
    return [s / 32768.0 for s in samples]


def from_float(samples: Sequence[float]) -> Pcm16:
    return array("h", (max(-32768, min(32767, round(s * 32767.0))) for s in samples))


def resample(samples: Sequence[int], src_rate: int, dst_rate: int) -> Pcm16:
    """Nearest-neighbour resampling, enough to splice 24 kHz TTS into a 16 kHz turn.

    Quality only matters on the playback path, which is real hardware, not this.
    """
    if src_rate == dst_rate:
        return array("h", samples)
    ratio = src_rate / dst_rate
    count = int(len(samples) / ratio)
    return array("h", (samples[min(len(samples) - 1, int(i * ratio))] for i in range(count)))


def duration(samples: Sequence[int], rate: int) -> float:
    return len(samples) / rate
