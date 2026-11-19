"""The parts of the audio devices that can be tested without opening one.

Opening the microphone or the speaker is not something a test suite may do on a
developer's machine, so `devices` keeps the process boundary thin and puts every
decision in these three pure functions. What stays unproven here is whether the two
commands are the right commands, which is a runbook step and not a test.
"""

from __future__ import annotations

import io
import json
from array import array

from hai_voice.audio import SAMPLE_RATE
from hai_voice.devices import pcm16_frames, pick_source, play_command, record_command

from .conftest import FIXTURES

BUILT_IN = "alsa_input.pci-0000_00_1f.3.analog-stereo"
HEADSET = "bluez_input.00:11:22:33:44:55"


def sources() -> list[dict]:
    """`pactl -f json list sources` on a laptop with a Bluetooth headset in HFP."""
    return json.loads((FIXTURES / "pactl_sources.json").read_text())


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


def test_recording_can_be_pinned_to_one_source():
    assert f"--device={BUILT_IN}" in record_command(device=BUILT_IN)
    assert not any(arg.startswith("--device") for arg in record_command())


def test_the_built_in_mic_is_chosen_over_a_bluetooth_headset():
    """A recording on the headset's mic flips it from A2DP to HFP, and the music or
    video playing through it stops (WirePlumber's autoswitch)."""
    assert len(sources()) == 4, "fixture: two monitors, the built-in mic, the headset"
    assert pick_source(sources()) == BUILT_IN


def test_with_only_a_headset_there_is_no_mic():
    only_headset = [s for s in sources() if s["name"] != BUILT_IN]

    assert pick_source(only_headset) is None


def test_the_owner_override_wins_even_for_a_headset():
    """Naming a device is a knowing choice; it is the way to other devices later."""
    assert pick_source(sources(), override=HEADSET) == HEADSET


def test_an_override_that_is_not_plugged_in_falls_back():
    assert pick_source(sources(), override="alsa_input.usb-gone") == BUILT_IN


def test_a_monitor_is_never_a_microphone():
    monitor = "alsa_output.pci-0000_00_1f.3.analog-stereo.monitor"
    only_monitors = [s for s in sources() if s["name"].endswith(".monitor")]

    assert pick_source(only_monitors) is None
    assert pick_source(sources(), override=monitor) == BUILT_IN
