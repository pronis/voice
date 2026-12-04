"""The seams the pipeline is assembled over.

Each one is the smallest surface an engine has to present, so a real engine and
a scripted test double are interchangeable and barge-in is testable offline.
"""

from __future__ import annotations

import enum
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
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
class StreamingTranscriber(Protocol):
    """Words while they are still being spoken, so a partial can be shown and an
    interruption can be kept instead of thrown away.

    A frame is a frame whether it arrived while listening or over playback, so the
    same decoder serves both callers. The sample rate is fixed when the decoder is
    built: a live stream does not change rate mid-utterance.

    Finding the end of an utterance is not this seam's job — `VAD` owns that, and an
    engine with its own endpointing must not be allowed to disagree with it.

    What is guaranteed is that the text never gets shorter, not that it only ever
    gains a suffix: a beam search legitimately revises a word it decoded earlier, and
    the longer, corrected hypothesis is the better one to show. Suppressing it to
    keep a strict prefix would freeze a transcript the engine already knows is wrong.
    So a caller replaces the text it is showing rather than appending to it, and an
    implementation whose engine can hand back something SHORTER suppresses that
    itself — the caller is never shown a retreat.
    """

    def reset(self) -> None:
        """Forget everything heard so far, so one instance serves many turns."""

    def accept_frame(self, frame: Sequence[int]) -> str | None:
        """One fixed-size frame in, the transcript so far out — `None` when nothing is new."""

    def finish(self) -> str | None:
        """No more audio this utterance: decode what is still buffered and return the
        final transcript, or `None` if nothing was heard.

        Engines hold a tail no `accept_frame` ever returned, so this may be the first
        and only sight of the last words — but it may equally return exactly the last
        partial, when the utterance was already complete at the final frame. That is
        not a fault. It does not end the turn — `reset` does, and a caller calls
        `finish` then `reset`.
        """


@dataclass(frozen=True)
class Transcript:
    """A batch transcription and how much the decoder believed it.

    `confidence` is the mean per-token probability in [0, 1]; 0.0 when nothing was
    decoded. Batch work has no speaker to ask, so the number rides along and the
    caller decides what a weak transcript is allowed to claim.
    """

    text: str
    confidence: float


@runtime_checkable
class FileTranscriber(Protocol):
    def transcribe_file(self, path: str) -> Transcript:
        """Transcribe a whole audio file — the batch seam, next to live `Transcriber`."""


@runtime_checkable
class ChatClient(Protocol):
    def reply(self, text: str) -> str: ...


@runtime_checkable
class Synthesizer(Protocol):
    def stream(self, text: str) -> Iterator[AudioChunk]:
        """Yield speech as it is generated; closing the generator cancels the rest."""


@runtime_checkable
class Speaker(Protocol):
    """Where a reply is actually heard, so there is something to interrupt.

    Without one the pipeline still fills `turn.audio` and barge-in still works on
    paper — but nobody hears the reply, so nobody has a reason to talk over it.
    Barge-in only becomes real once this seam is wired.

    `play` hands over one chunk and returns without waiting for it to be heard. The
    turn loop keeps the microphone in lockstep by reading the span of input that
    matches what it just handed over, so a `play` that blocked until the audio
    finished would read that span late and miss the interruption it exists to catch.

    The chunk arrives at its own rate rather than the turn's: `turn.audio` is
    resampled to one rate because it becomes one WAV, and doing that to the audio a
    person actually hears would put the pipeline's nearest-neighbour resampler on
    the only path where quality is audible.
    """

    def play(self, samples: Sequence[int], rate: int) -> None:
        """Hand over one chunk of speech. Returns before it has been heard."""

    def stop(self) -> None:
        """Drop whatever has been handed over but not yet heard.

        Barge-in is why this exists. A reply that keeps talking out of a buffer after
        the speaker was interrupted is the failure a user notices immediately, and
        letting the buffer drain is the default a device gives you for free.
        """
