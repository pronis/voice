"""The parts of the audio devices that can be tested without opening one.

Opening the microphone or the speaker is not something a test suite may do on a
developer's machine, so `devices` keeps the process boundary thin and puts every
decision in these three pure functions. What stays unproven here is whether the two
commands are the right commands, which is a runbook step and not a test.
"""

from __future__ import annotations

import io
from array import array

from hai_voice.audio import SAMPLE_RATE
from hai_voice.devices import pcm16_frames, play_command, record_command


def raw(samples: list[int]) -> io.BytesIO:
    return io.BytesIO(array("h", samples).tobytes())


def test_frames_come_out_whole_and_in_order():
    frames = list(pcm16_frames(raw([1] * 4 + [2] * 4), frame_size=4))

    assert [list(frame) for frame in frames] == [[1] * 4, [2] * 4]


def test_a_partial_frame_at_the_end_is_dropped():
    """Whole frames only, like `audio.frames`: a VAD with a fixed window cannot use a
    short tail, and padding one into silence hands it a pause nobody took."""
    frames = list(pcm16_frames(raw([1] * 4 + [2, 2]), frame_size=4))

    assert [list(frame) for frame in frames] == [[1] * 4]


def test_an_empty_stream_yields_nothing():
    assert list(pcm16_frames(raw([]), frame_size=4)) == []


def test_negative_samples_survive_the_round_trip():
    """PCM16 is signed, and reading it as unsigned is a silent way to get noise."""
    frames = list(pcm16_frames(raw([-32768, -1, 0, 32767]), frame_size=4))

    assert list(frames[0]) == [-32768, -1, 0, 32767]


def test_recording_asks_for_exactly_what_the_pipeline_speaks():
    command = record_command()

    assert command[0] == "parec"
    assert "--raw" in command, "a WAV header in the stream would be decoded as audio"
    assert "--format=s16le" in command
    assert f"--rate={SAMPLE_RATE}" in command
    assert "--channels=1" in command


def test_playback_uses_the_rate_it_is_given():
    """The synthesizer's rate, not the turn's — a reply is heard as it was generated."""
    command = play_command(24_000)

    assert command[0] == "pacat"
    assert "--rate=24000" in command
    assert "--raw" in command and "--channels=1" in command


def test_the_latency_knob_reaches_both_commands():
    assert "--latency-msec=120" in record_command(latency_ms=120)
    assert "--latency-msec=120" in play_command(24_000, latency_ms=120)
