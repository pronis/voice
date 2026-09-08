"""The command line's guards, and `--live` with the two devices replaced.

Opening audio hardware is not something a test suite may do on someone's machine,
so the microphone and the speaker are substituted here. That still leaves the part
worth covering: `run_live` is otherwise the one piece of wiring nothing exercises,
and a typo in it would only ever surface in front of a person with a microphone.
"""

from __future__ import annotations

from array import array

import pytest

from hai_voice.__main__ import main
from hai_voice.assembly import build_fake_pipeline
from hai_voice.interfaces import VadEvent

from .conftest import RecordingSynthesizer, ScriptedVAD


def test_the_file_mode_still_demands_both_files():
    for argv in ([], ["in.wav"]):
        with pytest.raises(SystemExit) as exit_code:
            main(argv)
        assert exit_code.value.code == 2


def test_live_refuses_files_rather_than_ignoring_them():
    """Passing a WAV to `--live` means the caller expected it to be read. Silently
    answering the microphone instead would be the wrong kind of helpful."""
    with pytest.raises(SystemExit) as exit_code:
        main(["--live", "in.wav", "out.wav"])

    assert exit_code.value.code == 2


class FakeMicrophone:
    """Twelve frames, then the audio ends — three turns at four frames each."""

    def __init__(self, frame_size, latency_ms=None):
        self.frame_size = frame_size
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def frames(self):
        for index in range(12):
            yield array("h", [index] * self.frame_size)


class FakeSpeaker:
    def __init__(self, latency_ms=None):
        self.played = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def play(self, samples, rate):
        self.played += 1

    def stop(self):
        pass


@pytest.fixture
def live(monkeypatch):
    """`--live` with both devices replaced and no engine loaded."""
    devices = {}

    def fake_build_pipeline(*args, speaker=None, live_transcript=False, **kwargs):
        assert live_transcript, "--live is the mode with somebody watching; partials belong on"
        script = {0: VadEvent.SPEECH_START, 2: VadEvent.SPEECH_END}
        pipeline = build_fake_pipeline(
            ScriptedVAD(script), partials=("what", "what time"), speaker=speaker
        )
        # One frame of reply rather than the fake assembly's tone, so a turn costs a
        # known four frames and the turn boundaries are the test's to decide.
        pipeline.synthesizer = RecordingSynthesizer(chunk_count=1, samples_per_chunk=512)
        return pipeline

    def fake_microphone(frame_size, latency_ms=None):
        devices["microphone"] = FakeMicrophone(frame_size, latency_ms)
        return devices["microphone"]

    def fake_speaker(latency_ms=None):
        devices["speaker"] = FakeSpeaker(latency_ms)
        return devices["speaker"]

    monkeypatch.setattr("hai_voice.__main__.build_pipeline", fake_build_pipeline)
    monkeypatch.setattr("hai_voice.__main__.Microphone", fake_microphone)
    monkeypatch.setattr("hai_voice.__main__.PipeWireSpeaker", fake_speaker)
    return devices


def test_live_answers_turns_and_shows_the_partials(live, capsys):
    assert main(["--live", "--turns", "2"]) == 0

    out, err = capsys.readouterr()
    assert out.count("heard: hello") == 2, "two turns were answered"
    assert "what time" in err, "the growing transcript was shown while the turn ran"


def test_live_plays_every_reply_through_the_speaker(live):
    main(["--live", "--turns", "2"])

    assert live["speaker"].played == 2, "both replies were handed to the device"


def test_live_closes_both_devices_even_though_the_session_ended_itself(live):
    main(["--live", "--turns", "1"])

    assert live["microphone"].closed and live["speaker"].closed


def test_live_reports_failure_when_it_heard_nothing(live, monkeypatch):
    """A session that answered nothing is not a success — a dead microphone and a
    silent room look identical from here, and exit 0 would hide both."""
    monkeypatch.setattr(FakeMicrophone, "frames", lambda self: iter(()))

    assert main(["--live"]) == 1
