"""The sherpa keyword spotter's adapter, the listen-only pipeline and `--dictate`,
all against stand-ins: no model, no microphone."""

import pytest

from pronis_voice.__main__ import dictate_lines, main
from pronis_voice.engines.sherpa_kws import SherpaWakeWord, keyword_line
from pronis_voice.engines.whisper import ScriptedTranscriber
from pronis_voice.interfaces import VadEvent
from pronis_voice.pipeline import VoicePipeline
from pronis_voice.wake import ScriptedWakeWord

from .conftest import ScriptedVAD


class FakeSpotter:
    """sherpa's KeywordSpotter surface: a hit appears once `hit_after` frames are in."""

    def __init__(self, hit_after: int) -> None:
        self.hit_after = hit_after
        self.streams = 0
        self.resets = 0

    def create_stream(self):
        self.streams += 1
        return FakeStream()

    def is_ready(self, stream) -> bool:
        return stream.pending > 0

    def decode_stream(self, stream) -> None:
        stream.pending -= 1
        stream.decoded += 1

    def get_result(self, stream) -> str:
        return "HEY_JARVIS" if stream.decoded == self.hit_after else ""

    def reset_stream(self, stream) -> None:
        self.resets += 1


class FakeStream:
    def __init__(self) -> None:
        self.pending = 0
        self.decoded = 0

    def accept_waveform(self, rate, samples) -> None:
        assert rate == 16_000 and len(samples) == 4
        self.pending += 1


def test_keyword_line_is_upper_cased_pieces_then_the_label():
    pieces = {"HEY JARVIS": ["▁HE", "Y", "▁JA", "R", "VI", "S"]}
    assert keyword_line("  hey   Jarvis ", pieces.__getitem__) == "▁HE Y ▁JA R VI S @HEY_JARVIS"


def test_an_empty_wake_phrase_is_refused():
    with pytest.raises(ValueError):
        keyword_line("   ", lambda text: [])


def test_the_spotter_fires_on_the_frame_of_the_hit_and_only_then():
    spotter = FakeSpotter(hit_after=3)
    wake = SherpaWakeWord(spotter)
    assert [wake.detect([0] * 4) for _ in range(5)] == [False, False, True, False, False]
    # reset_stream after a hit is what stops sherpa reporting the same keyword again
    assert spotter.resets == 1


def test_reset_starts_a_fresh_stream():
    spotter = FakeSpotter(hit_after=1)
    wake = SherpaWakeWord(spotter)
    wake.reset()
    assert spotter.streams == 2


def listener(fire_after: int, script: dict, transcript: str = "what is on today"):
    return VoicePipeline(
        vad=ScriptedVAD(script),
        transcriber=ScriptedTranscriber(transcript),
        chat=None,
        synthesizer=None,
        wake_word=ScriptedWakeWord(fire_after_frames=fire_after),
    )


def test_frames_before_the_wake_word_never_reach_the_vad():
    vad_script = {0: VadEvent.SPEECH_START, 5: VadEvent.SPEECH_END}
    pipeline = listener(fire_after=10, script=vad_script)
    turn = pipeline.hear(iter([[1] * 512] * 12))
    assert turn.heard_speech and turn.transcript == "what is on today"
    # ten frames dropped before the wake; the two after it are the whole utterance
    assert pipeline.transcriber.calls == [2 * 512]


def test_after_a_waited_wake_the_lead_in_reaches_the_transcriber():
    # wake at frame 5; the VAD declares the start 3 frames after it, so frames 5-7
    # are lead-in that holds the first word of "hey jarvis, what time…"
    vad_script = {3: VadEvent.SPEECH_START, 6: VadEvent.SPEECH_END}
    pipeline = listener(fire_after=4, script=vad_script)
    pipeline.hear(iter([[1] * 512] * 20))
    assert pipeline.transcriber.calls == [(3 + 4) * 512]


def test_an_always_armed_turn_keeps_the_lead_in_out_of_the_transcript():
    vad_script = {3: VadEvent.SPEECH_START, 6: VadEvent.SPEECH_END}
    pipeline = listener(fire_after=0, script=vad_script)
    pipeline.hear(iter([[1] * 512] * 20))
    assert pipeline.transcriber.calls == [4 * 512]


def test_a_listen_only_pipeline_refuses_to_answer():
    with pytest.raises(RuntimeError):
        listener(0, {}).run_turn([[0] * 512])


def test_dictate_prints_ready_then_one_line_per_utterance_and_ends_with_the_input():
    utterance = {1: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}
    pipeline = listener(fire_after=0, script=utterance, transcript="buy bread")
    events = list(dictate_lines(pipeline, [[1] * 512] * 8))  # two 4-frame utterances
    assert events == [{"ready": True}, {"heard": "buy bread"}, {"heard": "buy bread"}]


def test_dictate_stops_after_the_limit():
    utterance = {1: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}
    pipeline = listener(fire_after=0, script=utterance)
    assert len(list(dictate_lines(pipeline, [[1] * 512] * 100, limit=1))) == 2


def test_dictate_refuses_live_rather_than_picking_one():
    with pytest.raises(SystemExit) as exit_code:
        main(["--dictate", "--live"])
    assert exit_code.value.code == 2


class HearsNines:
    """A wake word heard in frames of 9s."""

    def reset(self) -> None:
        return None

    def detect(self, frame) -> bool:
        return frame[0] == 9


class HearsTwos:
    """A VAD that hears speech in frames of 2s: the room is quiet in frames of 1s."""

    frame_size = 512

    def __init__(self) -> None:
        self.speech = 0

    def reset(self) -> None:
        self.speech = 0

    def process(self, frame):
        if frame[0] != 2:
            return None
        self.speech += 1
        return {1: VadEvent.SPEECH_START, 3: VadEvent.SPEECH_END}.get(self.speech)


class KeepsSamples:
    def __init__(self) -> None:
        self.heard: list[list[int]] = []

    def transcribe(self, samples, rate: int) -> str:
        self.heard.append(list(samples))
        return "what is on today"


def test_a_wake_nobody_speaks_after_goes_back_to_waiting_for_the_phrase():
    """Without the give-up, a false wake turns the next voice in the room (a television)
    into a question; the cockpit's spotter gave up after the owner's quiet seconds too."""
    transcriber = KeepsSamples()
    woken: list[bool] = []
    pipeline = VoicePipeline(
        vad=HearsTwos(),
        transcriber=transcriber,
        chat=None,
        synthesizer=None,
        wake_word=HearsNines(),
        wake_timeout_frames=5,
        on_wake=woken.append,
    )
    # Woken at 0, nobody speaks, a voice at 10 that is not a question, woken again at 20.
    wake, quiet, voice = [9] * 512, [1] * 512, [2] * 512
    frames = [wake] + [quiet] * 9 + [voice] * 5 + [quiet] * 5 + [wake] + [voice] * 9

    turn = pipeline.hear(iter(frames))

    assert turn.heard_speech
    assert len(transcriber.heard) == 1
    assert transcriber.heard[0] == [9] * 512 + [2] * 512 * 3, (
        "the speech heard was the one after the second wake, with its lead-in"
    )
    assert woken == [True, False, True], "listening shown at each wake, cleared at the give-up"
