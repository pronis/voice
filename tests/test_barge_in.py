"""Speech during synthesis cancels the rest of the reply, mid-utterance."""

from pronis_voice.audio import frames, read_wav
from pronis_voice.engines.whisper import ScriptedTranscriber
from pronis_voice.gateway import EchoChatClient
from pronis_voice.interfaces import VadEvent
from pronis_voice.pipeline import VoicePipeline
from pronis_voice.wake import AlwaysAwake

from .conftest import RecordingSynthesizer, ScriptedVAD

CHUNK = 2_048
FRAMES_PER_CHUNK = CHUNK // 512  # 4 input frames arrive while one chunk plays


def build(script, synthesizer):
    return VoicePipeline(
        vad=ScriptedVAD(script),
        transcriber=ScriptedTranscriber("hello"),
        chat=EchoChatClient("one two three four five six seven eight"),
        synthesizer=synthesizer,
        wake_word=AlwaysAwake(),
    )


def uninterrupted_length(barge_in_wav):
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    samples, _ = read_wav(barge_in_wav)
    turn = build({0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END}, synthesizer).run_turn(
        frames(samples, 512)
    )
    assert not turn.interrupted
    return len(turn.audio), synthesizer


def test_a_full_reply_plays_when_nobody_speaks_over_it(barge_in_wav):
    length, synthesizer = uninterrupted_length(barge_in_wav)
    assert length == 8 * CHUNK
    assert synthesizer.emitted == 8
    assert not synthesizer.closed_early


def test_speech_during_synthesis_truncates_the_reply(barge_in_wav):
    full, _ = uninterrupted_length(barge_in_wav)
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    samples, _ = read_wav(barge_in_wav)
    # frames 0-1: the user's turn. Frame 10 lands during the third TTS chunk.
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END, 10: VadEvent.SPEECH_START}

    turn = build(script, synthesizer).run_turn(frames(samples, 512))

    assert turn.interrupted
    assert 0 < len(turn.audio) < full
    assert synthesizer.emitted < 8, "synthesis stopped instead of running to the end"
    assert synthesizer.closed_early, "the TTS generator must be closed, not merely abandoned"


def test_the_cut_lands_where_the_user_started_talking(barge_in_wav):
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    samples, _ = read_wav(barge_in_wav)
    # frames 2,3,4,5 play chunk 1; 6..9 play chunk 2; frame 6 is one frame into chunk 2
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END, 6: VadEvent.SPEECH_START}

    turn = build(script, synthesizer).run_turn(frames(samples, 512))

    assert turn.interrupted
    assert len(turn.audio) == CHUNK + 512
    assert synthesizer.emitted == 2


def test_barge_in_on_the_very_first_chunk_still_leaves_audio(barge_in_wav):
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    samples, _ = read_wav(barge_in_wav)
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END, 2: VadEvent.SPEECH_START}

    turn = build(script, synthesizer).run_turn(frames(samples, 512))

    assert turn.interrupted
    assert len(turn.audio) == 512
    assert synthesizer.emitted == 1


def test_speech_end_during_synthesis_is_not_a_barge_in(barge_in_wav):
    full, _ = uninterrupted_length(barge_in_wav)
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=CHUNK)
    samples, _ = read_wav(barge_in_wav)
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END, 7: VadEvent.SPEECH_END}

    turn = build(script, synthesizer).run_turn(frames(samples, 512))

    assert not turn.interrupted
    assert len(turn.audio) == full
