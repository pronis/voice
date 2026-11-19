"""The turn loop: listen, transcribe, ask the core, speak — and stop when spoken over.

Barge-in is the whole reason this is a loop and not four calls in a row: input
frames keep reaching the VAD *while* TTS is streaming, and speech there closes
the synthesis generator mid-utterance.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from .audio import SAMPLE_RATE, empty_pcm16, resample
from .interfaces import (
    VAD,
    ChatClient,
    Speaker,
    StreamingTranscriber,
    Synthesizer,
    Transcriber,
    VadEvent,
    WakeWord,
)
from .wake import AlwaysAwake

# Audio handed to the live decoder before the first word, so it does not decode that
# word badly. 0.5s is what scripts/live_asr_check.py gives the engines it measured.
LEAD_IN_SECONDS = 0.5


@dataclass
class Turn:
    transcript: str = ""
    reply: str = ""
    audio: Sequence[int] = field(default_factory=empty_pcm16)
    rate: int = SAMPLE_RATE
    interrupted: bool = False
    heard_speech: bool = False
    #: the live decode of the user's utterance, as it grew — empty without a live decoder
    partial_transcript: str = ""
    #: the words heard over the reply: what interrupted, kept instead of discarded
    interruption: str = ""

    @property
    def spoke(self) -> bool:
        return len(self.audio) > 0


class VoicePipeline:
    """WAV frames in, WAV samples out. Engines are injected; nothing is imported here."""

    def __init__(
        self,
        vad: VAD,
        transcriber: Transcriber,
        # None for a listen-only pipeline: `hear` uses neither, `run_turn` needs both.
        chat: ChatClient | None,
        synthesizer: Synthesizer | None,
        wake_word: WakeWord | None = None,
        rate: int = SAMPLE_RATE,
        streaming_transcriber: StreamingTranscriber | None = None,
        speaker: Speaker | None = None,
        # Frames after the wake phrase with no speech before listening for the phrase
        # again; None waits for any voice, however late.
        wake_timeout_frames: int | None = None,
        # Called with True the moment the phrase fires and with False when that wake
        # ends with nobody speaking, so whoever shows listening shows it while it is.
        on_wake: Callable[[bool], None] | None = None,
    ) -> None:
        self.vad = vad
        self.transcriber = transcriber
        self.chat = chat
        self.synthesizer = synthesizer
        self.wake_word = wake_word or AlwaysAwake()
        self.rate = rate
        self.streaming_transcriber = streaming_transcriber
        self.speaker = speaker
        self.wake_timeout_frames = wake_timeout_frames
        self.on_wake = on_wake

    def run_turn(self, source: Iterable[Sequence[int]]) -> Turn:
        if self.chat is None or self.synthesizer is None:
            raise RuntimeError("a listen-only pipeline can hear() but not run_turn()")
        stream = iter(source)
        turn = self.hear(stream)
        if not turn.heard_speech:
            return turn
        turn.reply = self.chat.reply(turn.transcript)
        self._speak(turn, stream)
        return turn

    def hear(self, stream: Iterator[Sequence[int]]) -> Turn:
        """The listening half of a turn: wait for the wake word, capture one utterance,
        transcribe it. `--dictate` stops here; `run_turn` goes on to answer.

        `stream` is an iterator, not an iterable, because `run_turn` keeps reading the
        same one for barge-in after this returns.
        """
        turn = Turn(rate=self.rate)
        self.vad.reset()
        self.wake_word.reset()
        if self.streaming_transcriber is not None:
            self.streaming_transcriber.reset()

        speech = self._listen(stream, turn)
        if turn.heard_speech:
            turn.transcript = self.transcriber.transcribe(speech, self.rate)
        return turn

    def _listen(self, stream: Iterator[Sequence[int]], turn: Turn) -> Sequence[int]:
        """Buffer from speech-start to speech-end. Exhausted input ends the utterance."""
        speech = empty_pcm16()
        capturing = False
        awake = False
        waited = False
        lead_in: deque[Sequence[int]] = deque(maxlen=self._lead_in_frames())
        unheard = 0
        for frame in stream:
            if not awake:
                awake = self.wake_word.detect(frame)
                if not awake:
                    waited = True
                    continue
                unheard = 0
                if self.on_wake is not None:
                    self.on_wake(True)
            event = self.vad.process(frame)
            if event is VadEvent.SPEECH_START:
                capturing = True
                turn.heard_speech = True
                for earlier in lead_in:
                    self._hear(earlier)
                    # A wake phrase that had to be waited for is usually followed by
                    # speech straight on ("hey jarvis, what time…"): the VAD wakes up
                    # mid-word and declares the start a few frames late, so the batch
                    # transcriber gets the lead-in too or it loses the first word.
                    if waited:
                        speech.extend(earlier)
                lead_in.clear()
            if capturing:
                speech.extend(frame)
                partial = self._hear(frame)
                if partial is not None:
                    turn.partial_transcript = partial
            else:
                lead_in.append(frame)
                unheard += 1
                if self.wake_timeout_frames is not None and unheard > self.wake_timeout_frames:
                    # A false wake must not turn the next voice in the room into a question.
                    awake = False
                    if self.on_wake is not None:
                        self.on_wake(False)
                    self.vad.reset()
                    self.wake_word.reset()
                    lead_in.clear()
                    continue
            if event is VadEvent.SPEECH_END and capturing:
                break
        if awake and not capturing and self.on_wake is not None:
            self.on_wake(False)  # the stream ended before anyone spoke
        tail = self._close_utterance()
        if tail is not None:
            turn.partial_transcript = tail
        return speech

    def _lead_in_frames(self) -> int:
        """How many pre-speech frames the live decoder is handed when capture starts.

        A streaming transducer needs audio before the first word or it decodes that
        word badly, and the bigger model did not fix it: measured 2026-09-11, the
        0.6B decoder hears "Remind me to buy bread" as "Mind me to buy bread" when
        the audio starts on the first phoneme, and the 70M Zipformer it replaced
        degraded "THE WIG BROWN FOX…" to "BROWN FOX STUMP…" the same way.
        `scripts/live_asr_check.py` gives the engines that lead-in, so without
        this the running pipeline would be worse than the numbers that chose
        the engine.

        The lead-in goes to the live decoder only, never into `speech`, unless a wake
        word had to be waited for: then the batch transcriber gets it too (see
        `_listen`). An always-armed turn hands it exactly the samples it always was.
        """
        return max(1, round(LEAD_IN_SECONDS * self.rate / self.vad.frame_size))

    def _hear(self, frame: Sequence[int]) -> str | None:
        """One frame into the live decoder — None when none is wired, or nothing is new."""
        if self.streaming_transcriber is None:
            return None
        return self.streaming_transcriber.accept_frame(frame)

    def _close_utterance(self) -> str | None:
        """Drain the decoder's buffered tail, then clear it for the next utterance.

        The user's words and the words spoken over the reply are two utterances through
        one decoder, and this is the boundary that keeps them from running together.
        """
        if self.streaming_transcriber is None:
            return None
        tail = self.streaming_transcriber.finish()
        self.streaming_transcriber.reset()
        return tail

    def _speak(self, turn: Turn, stream: Iterator[Sequence[int]]) -> None:
        """Play out the reply, feeding the VAD the input that arrives alongside it."""
        assert self.synthesizer is not None  # run_turn refused a listen-only pipeline
        out = empty_pcm16()
        chunks = self.synthesizer.stream(turn.reply)
        try:
            for chunk in chunks:
                played = resample(chunk.samples, chunk.rate, self.rate)
                # Handed over before the input span it covers is read, so playback and
                # the microphone advance together; see Speaker for why it must not block.
                if self.speaker is not None:
                    self.speaker.play(chunk.samples, chunk.rate)
                stop_at = self._monitor(len(played), stream, turn)
                if stop_at is None:
                    out.extend(played)
                    continue
                out.extend(played[:stop_at])
                turn.interrupted = True
                if self.speaker is not None:
                    self.speaker.stop()
                break
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
        turn.audio = out

    def _monitor(self, played: int, stream: Iterator[Sequence[int]], turn: Turn) -> int | None:
        """Consume the input that arrives while `played` samples go out.

        The frames go through the live decoder on the way past, so an interruption
        keeps its words instead of throwing them away. Only the VAD decides that one
        happened, though: the decoder is fed every frame, including the silence under
        the reply, and an engine that hallucinates on silence would otherwise leave
        words on a turn nobody interrupted. `_close_utterance` returns everything the
        decoder heard, so nothing is lost by waiting for the boundary to record it.

        Returns how much of the chunk was actually heard before the user spoke,
        or None if the chunk finished uninterrupted.
        """
        frame_size = self.vad.frame_size
        for index in range(math.ceil(played / frame_size)):
            frame = next(stream, None)
            if frame is None:
                return None
            self._hear(frame)
            if self.vad.process(frame) is VadEvent.SPEECH_START:
                tail = self._close_utterance()
                if tail is not None:
                    turn.interruption = tail
                return min(played, (index + 1) * frame_size)
        return None
