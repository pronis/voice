"""The model cache is picked at each use: ~/.cache/pronis/voice, else ~/.cache/hai-voice."""

import io
import tarfile

import pytest

from voice.engines import sherpa_kws

CASES = {
    "only old": (("hai-voice",), "hai-voice"),
    "only new": (("pronis/voice",), "pronis/voice"),
    "both": (("hai-voice", "pronis/voice"), "pronis/voice"),
    "neither": ((), "pronis/voice"),
}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return tmp_path


def lay_model(base, folder):
    model = base / folder / sherpa_kws.MODEL
    model.mkdir(parents=True)
    (model / "tokens.txt").write_text("x")
    return model


@pytest.mark.parametrize(("folders", "picked"), CASES.values(), ids=CASES)
def test_cache_dir_is_picked_per_use(cache, folders, picked):
    for folder in folders:
        (cache / folder).mkdir(parents=True)
    assert sherpa_kws.cache_dir() == cache / picked


def test_a_move_made_while_running_is_followed(cache):
    (cache / "hai-voice").mkdir()
    assert sherpa_kws.cache_dir() == cache / "hai-voice"
    (cache / "pronis/voice").mkdir(parents=True)
    assert sherpa_kws.cache_dir() == cache / "pronis/voice"


def test_a_model_in_the_old_folder_is_used_without_a_download(cache, monkeypatch):
    model = lay_model(cache, "hai-voice")
    (cache / "pronis/voice").mkdir(parents=True)  # a half-moved box: new folder exists, empty
    monkeypatch.setattr(sherpa_kws.urllib.request, "urlopen", lambda *a, **k: 1 / 0)
    assert sherpa_kws.fetch_model() == model


def test_the_new_folder_wins_when_both_hold_the_model(cache):
    lay_model(cache, "hai-voice")
    new = lay_model(cache, "pronis/voice")
    assert sherpa_kws.fetch_model() == new


@pytest.mark.parametrize(("folders", "picked"), CASES.values(), ids=CASES)
def test_a_download_lands_in_the_picked_folder(cache, monkeypatch, folders, picked):
    for folder in folders:
        (cache / folder).mkdir(parents=True)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as tar:
        data = b"t"
        info = tarfile.TarInfo(f"{sherpa_kws.MODEL}/tokens.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    buffer.seek(0)
    monkeypatch.setattr(sherpa_kws.urllib.request, "urlopen", lambda *a, **k: buffer)
    got = sherpa_kws.fetch_model()
    assert got == cache / picked / sherpa_kws.MODEL
    assert (got / "tokens.txt").read_text() == "t"
