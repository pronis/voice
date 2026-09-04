"""The seams the pipeline is assembled over.

Each one is the smallest surface an engine has to present, so a real engine and
a scripted test double are interchangeable and barge-in is testable offline.
"""

from __future__ import annotations

import enum
from collections.abc import Iterator, Sequence
from typing import Protocol, runtime_checkable


class VadEvent(enum.Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


class AudioChunk:
    """One unit of synthesized speech, as a streaming TTS emits it."""

    __slots__ = ("samples", "rate")

    def __init__(self, samples: Sequence[int], rate: int) -> None:
        self.samples = samples
        self.rate = rate

    def __len__(self) -> int:
        return len(self.samples)


@runtime_checkable
class VAD(Protocol):
    frame_size: int

    def reset(self) -> None: ...

    def process(self, frame: Sequence[int]) -> VadEvent | None:
        """One fixed-size frame in, at most one boundary event out."""


@runtime_checkable
class WakeWord(Protocol):
    def reset(self) -> None: ...

    def detect(self, frame: Sequence[int]) -> bool:
        """True once the wake phrase has been heard in the stream so far."""


@runtime_checkable
class Transcriber(Protocol):
    def transcribe(self, samples: Sequence[int], rate: int) -> str: ...


@runtime_checkable
class ChatClient(Protocol):
    def reply(self, text: str) -> str: ...


@runtime_checkable
class Synthesizer(Protocol):
    def stream(self, text: str) -> Iterator[AudioChunk]:
        """Yield speech as it is generated; closing the generator cancels the rest."""
