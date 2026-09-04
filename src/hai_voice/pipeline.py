"""The turn loop: listen, transcribe, ask the core, speak — and stop when spoken over.

Barge-in is the whole reason this is a loop and not four calls in a row: input
frames keep reaching the VAD *while* TTS is streaming, and speech there closes
the synthesis generator mid-utterance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from .audio import SAMPLE_RATE, empty_pcm16, resample
from .interfaces import VAD, ChatClient, Synthesizer, Transcriber, VadEvent, WakeWord
from .wake import AlwaysAwake


@dataclass
class Turn:
    transcript: str = ""
    reply: str = ""
    audio: Sequence[int] = field(default_factory=empty_pcm16)
    rate: int = SAMPLE_RATE
    interrupted: bool = False
    heard_speech: bool = False

    @property
    def spoke(self) -> bool:
        return len(self.audio) > 0


class VoicePipeline:
    """WAV frames in, WAV samples out. Engines are injected; nothing is imported here."""

    def __init__(
        self,
        vad: VAD,
        transcriber: Transcriber,
        chat: ChatClient,
        synthesizer: Synthesizer,
        wake_word: WakeWord | None = None,
        rate: int = SAMPLE_RATE,
    ) -> None:
        self.vad = vad
        self.transcriber = transcriber
        self.chat = chat
        self.synthesizer = synthesizer
        self.wake_word = wake_word or AlwaysAwake()
        self.rate = rate

    def run_turn(self, source: Iterable[Sequence[int]]) -> Turn:
        stream = iter(source)
        turn = Turn(rate=self.rate)
        self.vad.reset()
        self.wake_word.reset()

        speech = self._listen(stream, turn)
        if not turn.heard_speech:
            return turn

        turn.transcript = self.transcriber.transcribe(speech, self.rate)
        turn.reply = self.chat.reply(turn.transcript)
        self._speak(turn, stream)
        return turn

    def _listen(self, stream: Iterator[Sequence[int]], turn: Turn) -> Sequence[int]:
        """Buffer from speech-start to speech-end. Exhausted input ends the utterance."""
        speech = empty_pcm16()
        capturing = False
        awake = False
        for frame in stream:
            if not awake:
                awake = self.wake_word.detect(frame)
                if not awake:
                    continue
            event = self.vad.process(frame)
            if event is VadEvent.SPEECH_START:
                capturing = True
                turn.heard_speech = True
            if capturing:
                speech.extend(frame)
            if event is VadEvent.SPEECH_END and capturing:
                break
        return speech

    def _speak(self, turn: Turn, stream: Iterator[Sequence[int]]) -> None:
        """Play out the reply, feeding the VAD the input that arrives alongside it."""
        out = empty_pcm16()
        chunks = self.synthesizer.stream(turn.reply)
        try:
            for chunk in chunks:
                played = resample(chunk.samples, chunk.rate, self.rate)
                stop_at = self._monitor(len(played), stream)
                if stop_at is None:
                    out.extend(played)
                    continue
                out.extend(played[:stop_at])
                turn.interrupted = True
                break
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
        turn.audio = out

    def _monitor(self, played: int, stream: Iterator[Sequence[int]]) -> int | None:
        """Consume the input that arrives while `played` samples go out.

        Returns how much of the chunk was actually heard before the user spoke,
        or None if the chunk finished uninterrupted.
        """
        frame_size = self.vad.frame_size
        for index in range(math.ceil(played / frame_size)):
            frame = next(stream, None)
            if frame is None:
                return None
            if self.vad.process(frame) is VadEvent.SPEECH_START:
                return min(played, (index + 1) * frame_size)
        return None
