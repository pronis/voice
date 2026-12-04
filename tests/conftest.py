"""Scripted engine doubles. Nothing here loads a model or opens a socket."""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

import pytest

from pronis_voice.interfaces import VadEvent

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


class ScriptedVAD:
    """Emits a fixed event sequence at fixed frame indices.

    Barge-in has to be provable without a model, so the VAD's decisions are the
    test's input: `{3: SPEECH_START, 20: SPEECH_END}` is one utterance.
    """

    def __init__(self, script: dict[int, VadEvent], frame_size: int = 512) -> None:
        self.script = script
        self.frame_size = frame_size
        self.seen = 0

    def reset(self) -> None:
        self.seen = 0

    def process(self, frame: Sequence[int]) -> VadEvent | None:
        event = self.script.get(self.seen)
        self.seen += 1
        return event


class RecordingSynthesizer:
    """Yields `chunks` fixed-size chunks and records whether it was closed early."""

    def __init__(self, chunk_count: int = 8, samples_per_chunk: int = 2_048, rate: int = 16_000):
        self.chunk_count = chunk_count
        self.samples_per_chunk = samples_per_chunk
        self.rate = rate
        self.emitted = 0
        self.closed_early = False

    def stream(self, text: str):
        from pronis_voice.interfaces import AudioChunk

        try:
            for index in range(self.chunk_count):
                self.emitted = index + 1
                yield AudioChunk([index + 1] * self.samples_per_chunk, self.rate)
        except GeneratorExit:
            self.closed_early = True
            raise


@pytest.fixture
def utterance_wav() -> str:
    return str(FIXTURES / "utterance.wav")


@pytest.fixture
def barge_in_wav() -> str:
    return str(FIXTURES / "barge_in.wav")
