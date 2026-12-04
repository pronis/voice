"""The live decoder wired into the turn loop: partials while listening, and the
words that interrupted the reply kept instead of thrown away.

No model, no network — the scripted VAD decides where the utterance is and the
scripted streaming transcriber decides what was heard in it.
"""

from __future__ import annotations

from collections.abc import Sequence

from pronis_voice.assembly import build_fake_pipeline
from pronis_voice.engines.kokoro import ToneSynthesizer
from pronis_voice.engines.whisper import ScriptedStreamingTranscriber, ScriptedTranscriber
from pronis_voice.gateway import EchoChatClient
from pronis_voice.interfaces import VadEvent
from pronis_voice.pipeline import VoicePipeline

from .conftest import RecordingSynthesizer, ScriptedVAD

# one partial per frame; the repeat is a frame the decoder heard nothing new in
SCRIPT = ("what", "what time", "what time", "what time is it")
# the ending the decoder is still holding when the speaker stops
TAIL = "what time is it in Brussels"
CHUNK = 2_048  # 4 input frames arrive while one RecordingSynthesizer chunk plays


class Recorder(ScriptedStreamingTranscriber):
    """The scripted stand-in with a log, so the *order* of the calls is assertable."""

    def __init__(self, *partials: str, tail: str | None = None) -> None:
        super().__init__(*partials, tail=tail)
        self.log: list[str | None] = []
        self.finishes = 0
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1
        super().reset()

    def accept_frame(self, frame: Sequence[int]) -> str | None:
        partial = super().accept_frame(frame)
        self.log.append(partial)
        return partial

    def finish(self) -> str | None:
        self.finishes += 1
        return super().finish()


def source(count: int) -> list[list[int]]:
    return [[0] * 512 for _ in range(count)]


def build(script, streaming=None, synthesizer=None) -> VoicePipeline:
    return VoicePipeline(
        vad=ScriptedVAD(script),
        transcriber=ScriptedTranscriber("hello"),
        chat=EchoChatClient(),
        synthesizer=synthesizer or ToneSynthesizer(),
        streaming_transcriber=streaming,
    )


def test_no_live_decoder_leaves_the_turn_exactly_as_it_was():
    turn = build({0: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}).run_turn(source(4))

    assert turn.heard_speech and not turn.interrupted
    assert turn.transcript == "hello"
    assert turn.reply == "You said: hello"
    assert turn.spoke
    assert turn.partial_transcript == "" and turn.interruption == ""


def test_partials_grow_frame_by_frame_and_end_as_the_whole_utterance():
    decoder = Recorder(*SCRIPT)

    turn = build({0: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}, decoder).run_turn(source(4))

    # one call per captured frame, in order, the repeat reported as nothing new
    assert decoder.log == ["what", "what time", None, "what time is it"]
    assert turn.partial_transcript == SCRIPT[-1]
    assert turn.transcript == "hello", "the batch transcriber still owns the transcript"


def test_the_buffered_tail_reaches_the_turn():
    decoder = Recorder(*SCRIPT, tail=TAIL)

    turn = build({0: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}, decoder).run_turn(source(4))

    assert TAIL not in decoder.log, "no frame ever showed the tail"
    assert decoder.finishes == 1
    assert turn.partial_transcript == TAIL


def test_an_interrupted_turn_carries_the_words_that_interrupted_it():
    decoder = Recorder(*SCRIPT)
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    # frames 0-1 are the user's turn; frames 2-5 play chunk 1, frame 6 opens chunk 2
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END, 6: VadEvent.SPEECH_START}

    turn = build(script, decoder, synthesizer).run_turn(source(40))

    assert turn.interrupted
    assert len(turn.audio) == CHUNK + 512, "the cut still lands where the user started talking"
    assert turn.interruption == "what time is it"
    assert turn.partial_transcript == "what time", "the utterance kept its own partial"
    # the decode restarted at the script's first partial when playback began
    assert decoder.log == ["what", "what time", "what", "what time", None, "what time is it", None]


def test_the_fake_assembly_wires_a_live_decoder_only_when_asked():
    """`build_fake_pipeline` is the shape `build_pipeline` has: no live decoder unless
    one is asked for, so the default assembly is exactly what it always was."""
    script = {0: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}

    plain = build_fake_pipeline(ScriptedVAD(script))
    live = build_fake_pipeline(ScriptedVAD(script), partials=SCRIPT, tail=TAIL)

    assert plain.streaming_transcriber is None
    assert plain.run_turn(source(4)).partial_transcript == ""
    assert live.run_turn(source(4)).partial_transcript == TAIL


def test_the_decoder_gets_the_audio_before_the_first_word():
    """A streaming transducer decodes the opening word badly with no lead-in, and the
    benchmark that chose the engine gave it 0.5s of one. The pipeline must too."""
    decoder = Recorder(*SCRIPT)
    # speech starts at frame 3, so frames 0-2 are lead-in the VAD did not capture
    pipeline = build({3: VadEvent.SPEECH_START, 5: VadEvent.SPEECH_END}, decoder)

    turn = pipeline.run_turn(source(6))

    assert pipeline._lead_in_frames() >= 3, "0.5s at 512-sample frames holds well over 3"
    assert len(decoder.log) == 6, "3 lead-in frames + frames 3, 4 and 5"
    assert turn.heard_speech


def test_the_lead_in_never_reaches_the_batch_transcriber():
    """Only the live decoder gets pre-speech audio; `speech` stays what it always was."""
    lengths = []

    class Watching(ScriptedTranscriber):
        def transcribe(self, samples, rate):
            lengths.append(len(samples))
            return super().transcribe(samples, rate)

    script = {3: VadEvent.SPEECH_START, 5: VadEvent.SPEECH_END}
    pipeline = build(script, Recorder(*SCRIPT))
    pipeline.transcriber = Watching("hello")

    pipeline.run_turn(source(6))

    assert lengths == [3 * 512], "frames 3, 4, 5 only — the lead-in is not in it"


def test_a_turn_nobody_interrupted_keeps_no_interruption():
    """The decoder is fed the silence under the reply too, and some engines emit text
    on silence. Only the VAD says an interruption happened."""
    decoder = Recorder(*SCRIPT)
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    # speech in the first two frames and never again — nothing interrupts the reply
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END}

    turn = build(script, decoder, synthesizer).run_turn(source(40))

    heard_over_the_reply = [p for p in decoder.log[2:] if p is not None]
    assert heard_over_the_reply, "the decoder must speak over playback or this proves nothing"
    assert not turn.interrupted
    assert turn.interruption == ""


def test_the_decoder_is_reset_between_turns():
    decoder = Recorder(*SCRIPT)
    pipeline = build({0: VadEvent.SPEECH_START, 5: VadEvent.SPEECH_END}, decoder)

    first = pipeline.run_turn(source(6))
    second = pipeline.run_turn(source(2))  # input runs out two frames in

    assert first.partial_transcript == "what time is it"
    assert second.partial_transcript == "what time", "turn two re-heard the script from the start"
