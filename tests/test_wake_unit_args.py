"""The wake unit takes its extra arguments from wake.env under either key, PRONIS_ first.

The box step rewrites HAI_WAKE_ARGS to PRONIS_WAKE_ARGS in wake.env; until F7b a box that has not
been rewritten, or a drop-in that still sets the old key, must keep its microphone choice. The
unit's own ExecStart runs here with a stand-in interpreter that prints the arguments it was given.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
UNIT = ROOT / "units" / "pronis-wake.service"


def _run(tmp_path: Path, env: dict[str, str]) -> list[str]:
    python = tmp_path / ".local/share/pronis/root/voice/.venv-live/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
    python.chmod(0o755)
    line = next(ln for ln in UNIT.read_text().splitlines() if ln.startswith("ExecStart="))
    command = line.removeprefix("ExecStart=")
    # What systemd does before it starts the program: specifiers, then `$$` into `$`.
    command = command.replace("%h", str(tmp_path)).replace("$$", "$")
    words = re.fullmatch(r"/bin/sh -c '(.*)'", command)
    assert words, command
    clean = {"PATH": os.environ["PATH"], **env}
    done = subprocess.run(["/bin/sh", "-c", words.group(1)], env=clean, capture_output=True,
                          text=True, timeout=30, check=True)
    return done.stdout.split()


def test_the_unit_reads_wake_env_from_the_pronis_folder_and_sets_no_default() -> None:
    text = UNIT.read_text()
    assert "EnvironmentFile=-%h/.config/pronis/wake.env" in text
    assert not re.search(r"^Environment=(PRONIS|HAI)_WAKE_ARGS", text, re.M), (
        "a default of either key is always 'set' and would beat the other")


@pytest.mark.parametrize(("env", "extra"), [
    ({}, []),
    ({"HAI_WAKE_ARGS": "--source mic.one"}, ["--source", "mic.one"]),
    ({"PRONIS_WAKE_ARGS": "--source mic.two"}, ["--source", "mic.two"]),
    ({"PRONIS_WAKE_ARGS": "--source mic.two", "HAI_WAKE_ARGS": "--source mic.one"},
     ["--source", "mic.two"]),
    ({"PRONIS_WAKE_ARGS": "", "HAI_WAKE_ARGS": "--source mic.one"}, []),
])
def test_either_key_in_wake_env_reaches_the_service(tmp_path, env, extra) -> None:
    assert _run(tmp_path, env) == ["-m", "hai_voice", "--wake-service", *extra]
