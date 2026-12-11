"""The readers take `PRONIS_X` only (rename plan F7b)."""

import pytest

from voice import transcribe_server
from voice.engines import sherpa_onnx as sherpa
from voice.transcribe_queue import main as queue_main


@pytest.fixture
def only_new(monkeypatch):
    def set_new(**names: str) -> None:
        for name, value in names.items():
            monkeypatch.delenv(f"HAI_{name}", raising=False)  # the old name must not matter
            monkeypatch.setenv(f"PRONIS_{name}", value)
    return set_new


def test_the_stream_model_reads_the_new_name(only_new):
    only_new(VOICE_STREAM_MODEL="no-such-model")
    with pytest.raises(ValueError, match="no-such-model"):
        sherpa.load()


def test_the_texting_vault_reads_the_new_name(only_new, tmp_path, capsys):
    only_new(TEXTING_VAULT=str(tmp_path / "missing"))
    with pytest.raises(SystemExit):
        queue_main([])
    assert "missing: not a directory" in capsys.readouterr().err


def test_the_whisper_server_reads_the_new_names(only_new, monkeypatch):
    model = sorted(transcribe_server.ALLOWED_MODELS)[0]
    only_new(WHISPER_PORT="1234", WHISPER_MODEL=model, WHISPER_IDLE_S="7")
    seen = []
    monkeypatch.setattr(transcribe_server, "ensure_cuda_libs", lambda: None)
    monkeypatch.setattr(transcribe_server, "name_process", lambda: None)
    monkeypatch.setattr(transcribe_server, "serve", lambda *args: seen.append(args) or 0)
    assert transcribe_server.main(["serve-transcribe"]) == 0
    port, _, picked, idle = seen[0]
    assert (port, picked, idle) == (1234, model, 7.0)
