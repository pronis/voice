"""Turns back to back on one continuous source, and the reply actually heard.

No microphone and no speaker: `RecordingSpeaker` stands in for the device, and the
source is a list whose frames carry their own index so a test can tell which turn
saw which audio.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence

from pronis_voice.assembly import build_fake_pipeline
from pronis_voice.engines.kokoro import ToneSynthesizer
from pronis_voice.engines.whisper import ScriptedStreamingTranscriber, ScriptedTranscriber
from pronis_voice.gateway import EchoChatClient
from pronis_voice.interfaces import StreamingTranscriber, VadEvent
from pronis_voice.pipeline import VoicePipeline
from pronis_voice.session import Announcing, announce_partials, run_session

from .conftest import RecordingSynthesizer, ScriptedVAD

# `ScriptedVAD.reset` rewinds, so every turn replays this: one utterance, three frames.
ONE_UTTERANCE = {0: VadEvent.SPEECH_START, 2: VadEvent.SPEECH_END}


class RecordingSpeaker:
    """What was handed over to be heard, and whether it was ever cut off."""

    def __init__(self) -> None:
        self.played: list[tuple[int, int]] = []
        self.stops = 0

    def play(self, samples: Sequence[int], rate: int) -> None:
        self.played.append((len(samples), rate))

    def stop(self) -> None:
        self.stops += 1


class WatchingTranscriber(ScriptedTranscriber):
    """Records the first sample of every utterance it is given.

    Frames are numbered, so the first sample names the frame the turn started on —
    which is how continuity across turns is proven rather than assumed.
    """

    def __init__(self, text: str = "hello") -> None:
        super().__init__(text)
        self.starts: list[int] = []

    def transcribe(self, samples: Sequence[int], rate: int) -> str:
        self.starts.append(samples[0] if len(samples) else -1)
        return super().transcribe(samples, rate)


def numbered(count: int) -> list[array]:
    """`count` frames, each filled with its own index."""
    return [array("h", [index] * 512) for index in range(count)]


def build(script, synthesizer=None, speaker=None, transcriber=None) -> VoicePipeline:
    return VoicePipeline(
        vad=ScriptedVAD(script),
        transcriber=transcriber or ScriptedTranscriber("hello"),
        chat=EchoChatClient(),
        synthesizer=synthesizer or RecordingSynthesizer(chunk_count=0),
        speaker=speaker,
    )


def test_one_source_carries_across_turns():
    """The point of the whole module: the microphone does not restart between turns.

    Each turn consumes three frames, so a second turn that began at frame 0 again
    would mean a reopened source and a lost gap.
    """
    transcriber = WatchingTranscriber()
    pipeline = build(ONE_UTTERANCE, transcriber=transcriber)

    turns = list(run_session(pipeline, iter(numbered(12))))

    assert len(turns) == 4
    assert transcriber.starts == [0, 3, 6, 9], "each turn resumed where the last one stopped"


def test_a_session_ends_when_the_audio_does():
    pipeline = build(ONE_UTTERANCE)

    turns = list(run_session(pipeline, iter(numbered(3))))

    assert len(turns) == 1, "the second turn heard no speech, which ends the session"


def test_a_limit_stops_the_session_early():
    transcriber = WatchingTranscriber()
    pipeline = build(ONE_UTTERANCE, transcriber=transcriber)

    turns = list(run_session(pipeline, iter(numbered(12)), limit=2))

    assert len(turns) == 2
    assert transcriber.starts == [0, 3]


def test_the_speaker_hears_the_chunk_at_the_synthesizers_own_rate():
    """Not the turn's rate: `turn.audio` is resampled because it becomes one WAV, and
    putting the nearest-neighbour resampler on the audio a person hears is the one
    place that quality is audible."""
    speaker = RecordingSpeaker()
    synthesizer = RecordingSynthesizer(chunk_count=3, samples_per_chunk=2_048, rate=24_000)

    turn = build(ONE_UTTERANCE, synthesizer, speaker).run_turn(iter(numbered(40)))

    assert speaker.played == [(2_048, 24_000)] * 3
    assert turn.rate == 16_000 and len(turn.audio) == 3 * 1_365, "the WAV was still resampled"


def test_barge_in_cuts_the_speaker_off():
    """A reply that keeps talking out of a buffer after being interrupted is the
    failure a user notices immediately."""
    speaker = RecordingSpeaker()
    synthesizer = RecordingSynthesizer(chunk_count=8, samples_per_chunk=2_048)
    script = {0: VadEvent.SPEECH_START, 1: VadEvent.SPEECH_END, 6: VadEvent.SPEECH_START}

    turn = build(script, synthesizer, speaker).run_turn(iter(numbered(40)))

    assert turn.interrupted
    assert speaker.stops == 1


def test_an_uninterrupted_reply_is_never_cut_off():
    speaker = RecordingSpeaker()
    synthesizer = RecordingSynthesizer(chunk_count=3, samples_per_chunk=2_048)

    turn = build(ONE_UTTERANCE, synthesizer, speaker).run_turn(iter(numbered(40)))

    assert not turn.interrupted
    assert speaker.stops == 0, "letting it finish is not the same as cutting it off"


def test_a_pipeline_with_no_speaker_is_exactly_what_it_was():
    synthesizer = RecordingSynthesizer(chunk_count=3, samples_per_chunk=2_048)

    turn = build(ONE_UTTERANCE, synthesizer).run_turn(iter(numbered(40)))

    assert turn.spoke and not turn.interrupted


def test_every_partial_is_announced_while_the_turn_is_still_running():
    seen: list[str] = []
    pipeline = build_fake_pipeline(
        ScriptedVAD(ONE_UTTERANCE), partials=("what", "what time"), tail="what time is it"
    )
    announce_partials(pipeline, seen.append)

    turn = pipeline.run_turn(iter(numbered(3)))

    assert seen == ["what", "what time", "what time is it"]
    assert turn.partial_transcript == "what time is it"


def test_the_tail_is_announced_too():
    """`finish` is often the only sight of the last words, so a caller told about
    every frame but not about the tail shows a line that stops short."""
    seen: list[str] = []
    decoder = Announcing(ScriptedStreamingTranscriber("hi", tail="hi there"), seen.append)

    decoder.accept_frame([0] * 512)
    assert decoder.finish() == "hi there"

    assert seen == ["hi", "hi there"]


def test_announcing_is_a_streaming_transcriber():
    decoder = Announcing(ScriptedStreamingTranscriber("hi"), lambda text: None)

    assert isinstance(decoder, StreamingTranscriber)


def test_announce_partials_does_nothing_without_a_live_decoder():
    pipeline = build_fake_pipeline(ScriptedVAD(ONE_UTTERANCE))

    announce_partials(pipeline, lambda text: None)

    assert pipeline.streaming_transcriber is None


def test_the_fake_assembly_takes_a_speaker():
    speaker = RecordingSpeaker()
    pipeline = build_fake_pipeline(ScriptedVAD(ONE_UTTERANCE), speaker=speaker)
    pipeline.synthesizer = ToneSynthesizer()

    pipeline.run_turn(iter(numbered(40)))

    assert speaker.played, "the reply reached the speaker"
