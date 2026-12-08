"""Every `HAI_X` reader also takes `PRONIS_X`, the new name first (rename plan F2, R3b)."""

import re
from pathlib import Path

import pytest

from voice import transcribe_server
from voice.engines import sherpa_onnx as sherpa
from voice.pronis_env import env
from voice.transcribe_queue import main as queue_main

ROOT = Path(__file__).resolve().parent.parent
# The helper's own file names the variables it is asked for; nothing else may read one raw.
FILES = [*ROOT.joinpath("src").rglob("*.py"), *ROOT.glob("web/*.sh"), *ROOT.glob("scripts/*")]
SOURCES = [p for p in FILES if p.is_file() and p.name != "pronis_env.py"]
RAW_PY = re.compile(
    r"""(environ(\.get)?\(?\[?\s*|getenv\(\s*|\.get\(\s*)["']HAI_"""
    r"""|["']HAI_\w+["']\s+in\s+os\.environ"""
)
SHELL = re.compile(r"\$\{?HAI_(\w+)")


def raw_readers() -> list[str]:
    found = []
    for path in SOURCES:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if path.suffix == ".py" and RAW_PY.search(line):
                found.append(f"{path.relative_to(ROOT)}:{number}")
            for match in SHELL.finditer(line) if path.suffix != ".py" else ():
                if f"PRONIS_{match.group(1)}" not in line:
                    found.append(f"{path.relative_to(ROOT)}:{number}")
    return found


def test_no_reader_takes_the_old_name_alone():
    assert len(SOURCES) > 10, SOURCES
    assert raw_readers() == []


def test_the_new_name_wins_then_the_old_then_the_default(monkeypatch):
    monkeypatch.delenv("PRONIS_X", raising=False)
    monkeypatch.delenv("HAI_X", raising=False)
    assert env("HAI_X", "d") == "d"
    monkeypatch.setenv("HAI_X", "old")
    assert env("HAI_X", "d") == "old"
    monkeypatch.setenv("PRONIS_X", "")
    assert env("HAI_X", "d") == ""
    monkeypatch.setenv("PRONIS_X", "new")
    assert env("HAI_X", "d") == "new"


@pytest.fixture
def only_new(monkeypatch):
    def set_new(**names: str) -> None:
        for name, value in names.items():
            monkeypatch.delenv(f"HAI_{name}", raising=False)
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
