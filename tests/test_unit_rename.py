"""The addon's units carry only the pronis name: no alias, no old link, no old unit named.

systemd's own `--test` mode loads the real units, so a dependency on a unit that does not exist
shows up as a failed load (docs/plans/2026-12-04-pronis-rename.md, F7b).
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
UNITS = ROOT / "units"
SYSTEMD = Path("/usr/lib/systemd/systemd")
# The root's units these ones hang from; stand-ins make `--test` load them.
NEIGHBOURS = ["pronis.target", "pronis-surface.service"]


def _files() -> list[Path]:
    files = sorted(UNITS.glob("*.service"))
    assert files, "no unit files; the rest asserts nothing"
    return files


def test_each_unit_has_the_new_name_and_nothing_at_the_old_one() -> None:
    assert [p for p in UNITS.iterdir() if p.is_symlink()] == []
    for unit in _files():
        assert unit.name.startswith("pronis-"), unit.name
        text = unit.read_text()
        assert "Alias=" not in text, unit.name
        assert not re.search(r"(?<![a-z])hai[-.]", text), unit.name


def test_the_manifest_lists_the_real_files() -> None:
    import tomllib

    listed = tomllib.loads((ROOT / "addon.toml").read_text())["units"]["files"]
    assert sorted(Path(f).name for f in listed) == sorted(p.name for p in _files())
    assert not (ROOT / "hai-addon.toml").exists()


@pytest.mark.skipif(not SYSTEMD.is_file(), reason="no systemd manager to load units")
def test_every_unit_loads_once_under_its_name(tmp_path: Path) -> None:
    units = tmp_path / "home/.config/systemd/user"
    units.mkdir(parents=True)
    for name in NEIGHBOURS:
        body = "[Unit]\nDescription=stand-in\n"
        if name.endswith(".service"):
            body += "[Service]\nExecStart=/bin/true\n"
        (units / name).write_text(body)
    names = [p.name for p in _files()]
    for unit in _files():  # `systemctl link`
        (units / unit.name).symlink_to(unit)
    (units / "zz-check.target").write_text("[Unit]\nWants=" + " ".join(names) + "\n")
    home = units.parents[2]
    (home / "run").mkdir(mode=0o700)
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "XDG_RUNTIME_DIR": str(home / "run"),
           "SYSTEMD_UNIT_PATH": f"{units}:/usr/lib/systemd/user", "SYSTEMD_LOG_LEVEL": "info"}
    command = [str(SYSTEMD), "--test", "--user", "--no-pager", "--unit=zz-check.target"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    out = done.stdout + done.stderr
    assert re.search(r"(?:→|->) Unit zz-check.target:", out), out[-2000:]
    assert "Failed to load configuration" not in out, out[-2000:]
    loaded = re.findall(r"(?:→|->) Unit ([^\n:]+):", out)
    for name in names:
        assert loaded.count(name) == 1, name
