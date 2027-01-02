"""faster-whisper behind the `Transcriber` seam, CPU int8 by default.

The buffered utterance goes in as an in-memory WAV rather than a numpy array,
which keeps numpy out of this package entirely.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

from ..audio import wav_bytes

DEFAULT_MODEL = "distil-small.en"


class FasterWhisperTranscriber:
    def __init__(
        self, model, language: str | None = None, beam_size: int = 5, vad_filter: bool = False
    ) -> None:
        self.model = model
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter

    def transcribe(self, samples: Sequence[int], rate: int) -> str:
        if not len(samples):
            return ""
        audio = io.BytesIO(wav_bytes(samples, rate))
        segments, _info = self.model.transcribe(
            audio, language=self.language, beam_size=self.beam_size, vad_filter=self.vad_filter
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    def warm(self) -> None:
        """One second of silence through the model: the first decode on a GPU sets it up, which
        takes about a second that a person's first sentence would otherwise wait for."""
        silence = wav_bytes([0] * 16000, 16000)
        for vad in {False, self.vad_filter}:
            segments, _info = self.model.transcribe(
                io.BytesIO(silence), language="en", beam_size=self.beam_size, vad_filter=vad
            )
            list(segments)  # the decode runs as its segments are read


class ScriptedTranscriber:
    """Returns fixed text — the STT stand-in for wiring and barge-in tests."""

    def __init__(self, *transcripts: str) -> None:
        self.transcripts = list(transcripts) or [""]
        self.calls: list[int] = []

    def transcribe(self, samples: Sequence[int], rate: int) -> str:
        self.calls.append(len(samples))
        index = min(len(self.calls) - 1, len(self.transcripts) - 1)
        return self.transcripts[index]


class ScriptedStreamingTranscriber:
    """Replays one partial per frame — the live-STT stand-in for partials and barge-in.

    A scripted partial identical to the one before it comes back as `None`, which is
    how a real decoder says it has heard nothing new since the last frame. Frames past
    the end of the script are silence.

    `tail` is the final transcript only `finish` reveals — the buffered ending a real
    streaming decoder cannot emit until the audio stops. Script it as an extension of
    the last partial, because that is the contract the seam promises.
    """

    def __init__(self, *partials: str, tail: str | None = None) -> None:
        self.partials = list(partials)
        self.tail = tail
        self.frames_seen = 0
        self.last: str | None = None

    def reset(self) -> None:
        self.frames_seen = 0
        self.last = None

    def accept_frame(self, frame: Sequence[int]) -> str | None:
        index = self.frames_seen
        self.frames_seen += 1
        if index >= len(self.partials):
            return None
        if index and self.partials[index] == self.partials[index - 1]:
            return None
        self.last = self.partials[index]
        return self.last

    def finish(self) -> str | None:
        if self.last is None:
            return None
        return self.tail or self.last


def load(
    model_size: str = DEFAULT_MODEL,
    device: str = "cpu",
    compute_type: str = "int8",
    language: str | None = "en",
) -> FasterWhisperTranscriber:
    """First call downloads the weights to the HuggingFace cache (~500 MB for distil-small)."""
    from faster_whisper import WhisperModel

    return FasterWhisperTranscriber(
        WhisperModel(model_size, device=device, compute_type=compute_type), language=language
    )
