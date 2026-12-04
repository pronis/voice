from array import array

import pytest

from pronis_voice.audio import (
    SAMPLE_RATE,
    frames,
    from_float,
    read_wav,
    resample,
    to_float,
    wav_bytes,
    write_wav,
)


def test_fixture_wav_is_mono_16k(utterance_wav):
    samples, rate = read_wav(utterance_wav)
    assert rate == SAMPLE_RATE
    assert len(samples) == int(1.4 * SAMPLE_RATE)
    assert max(samples) > 5_000  # the burst is audible, not a silent file


def test_wav_round_trip(tmp_path, utterance_wav):
    samples, rate = read_wav(utterance_wav)
    out = tmp_path / "copy.wav"
    write_wav(str(out), samples, rate)
    again, again_rate = read_wav(str(out))
    assert (again_rate, list(again)) == (rate, list(samples))


def test_wav_bytes_matches_written_file(tmp_path):
    samples = array("h", [0, 1_000, -1_000, 32_767])
    out = tmp_path / "x.wav"
    write_wav(str(out), samples)
    assert out.read_bytes() == wav_bytes(samples)


def test_float_round_trip_is_lossless_enough():
    original = array("h", [-32_768, -1, 0, 1, 32_767])
    again = from_float(to_float(original))
    assert all(abs(a - b) <= 1 for a, b in zip(original, again, strict=True))


def test_frames_drops_the_partial_tail():
    got = list(frames(range(1_100), 512))
    assert [len(f) for f in got] == [512, 512]
    assert list(got[1]) == list(range(512, 1_024))


@pytest.mark.parametrize("src,dst", [(24_000, 16_000), (16_000, 24_000), (16_000, 16_000)])
def test_resample_length_follows_the_rate(src, dst):
    out = resample(array("h", [100] * src), src, dst)
    assert abs(len(out) - dst) <= 1
    assert set(out) == {100}
