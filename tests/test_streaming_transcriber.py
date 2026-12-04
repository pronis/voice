"""The live-STT seam driven frame by frame — no model, no network."""

import itertools

from pronis_voice.engines.whisper import ScriptedStreamingTranscriber
from pronis_voice.interfaces import StreamingTranscriber

# one partial per frame; the repeat is a frame the decoder heard nothing new in
SCRIPT = ("what", "what time", "what time", "what time is it")
# the ending the decoder is still holding when the speaker stops
TAIL = "what time is it in Brussels"
FRAME = [0] * 512


def drive(transcriber, count: int = len(SCRIPT)) -> list[str | None]:
    return [transcriber.accept_frame(FRAME) for _ in range(count)]


def test_the_stand_in_is_a_streaming_transcriber():
    assert isinstance(ScriptedStreamingTranscriber(*SCRIPT), StreamingTranscriber)


def test_nothing_new_since_the_last_frame_is_none():
    assert drive(ScriptedStreamingTranscriber(*SCRIPT)) == [
        "what",
        "what time",
        None,
        "what time is it",
    ]


def test_frames_past_the_end_of_speech_say_nothing():
    assert drive(ScriptedStreamingTranscriber("hi"), count=3) == ["hi", None, None]


def test_reset_clears_the_decoder_state():
    transcriber = ScriptedStreamingTranscriber(*SCRIPT)

    first = drive(transcriber)
    transcriber.reset()
    second = drive(transcriber)

    assert any(partial is not None for partial in first)
    assert second == first


def test_partials_only_grow():
    partials = [p for p in drive(ScriptedStreamingTranscriber(*SCRIPT)) if p is not None]

    assert len(partials) > 1
    for earlier, later in itertools.pairwise(partials):
        assert later.startswith(earlier) and len(later) > len(earlier)


def test_the_last_partial_is_the_whole_utterance():
    partials = [p for p in drive(ScriptedStreamingTranscriber(*SCRIPT)) if p is not None]

    assert partials[-1] == SCRIPT[-1]


def test_finish_reveals_the_buffered_tail():
    transcriber = ScriptedStreamingTranscriber(*SCRIPT, tail=TAIL)

    partials = drive(transcriber)

    assert TAIL not in partials  # no frame ever showed it
    assert transcriber.finish() == TAIL


def test_finish_extends_the_last_partial():
    transcriber = ScriptedStreamingTranscriber(*SCRIPT, tail=TAIL)

    last = [p for p in drive(transcriber) if p is not None][-1]

    assert transcriber.finish().startswith(last)


def test_finish_after_hearing_nothing_is_none():
    transcriber = ScriptedStreamingTranscriber(*SCRIPT, tail=TAIL)

    assert transcriber.finish() is None
    assert drive(transcriber, count=0) == []
    assert transcriber.finish() is None


def test_finish_twice_invents_nothing():
    transcriber = ScriptedStreamingTranscriber(*SCRIPT, tail=TAIL)
    drive(transcriber)

    assert transcriber.finish() == transcriber.finish()


def test_finish_does_not_end_the_turn_reset_does():
    transcriber = ScriptedStreamingTranscriber(*SCRIPT, tail=TAIL)

    first = drive(transcriber)
    assert transcriber.finish() == TAIL
    transcriber.reset()
    second = drive(transcriber)

    assert second == first
    assert transcriber.finish() == TAIL
