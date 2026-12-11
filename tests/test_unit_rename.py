"""The addon's units carry the pronis name and still answer to the old one, on a box in any state.

A box that has pulled but not yet re-linked still has absolute links
`~/.config/systemd/user/hai-<x>` into this checkout's `units/hai-<x>`, which is now a relative
link to the renamed file; the root's addon step (`addons.apply`) replaces them with relative
links inside the unit folder. systemd 259 loads a link that leaves its unit folder under the
link's own name, so a pronis link beside an old absolute one runs the same file twice: the last
test below shows it, which is why the root's step must rewrite the old links first
(docs/plans/2026-12-04-pronis-rename.md, F7a). systemd's own `--test` mode loads the real units.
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
# What the units name by their old name until F7b: the stand-ins make `--test` load them.
OLD_ONLY_NEIGHBOURS = [
    "hai.target", "hai-surface.service", "hai-senses.service", "hai-tuwunel.service",
]


def _files() -> list[Path]:
    files = sorted(p for p in UNITS.glob("*.service") if not p.is_symlink())
    assert files, "no unit files; the rest asserts nothing"
    return files


def _old(name: str) -> str:
    return "hai" + name.removeprefix("pronis")


def _instance(name: str) -> str:
    return name.replace("@.", "@x.")


def test_each_unit_has_the_new_name_an_alias_and_a_link_at_the_old_one() -> None:
    for unit in _files():
        assert unit.name.startswith("pronis-"), unit.name
        lines = unit.read_text().splitlines()
        aliases = [line.removeprefix("Alias=").split()
                   for line in lines if line.startswith("Alias=")]
        assert aliases == [[_old(unit.name)]], unit.name
        link = UNITS / _old(unit.name)
        assert link.is_symlink() and os.readlink(link) == unit.name, link.name
    links = [p for p in UNITS.glob("*.service") if p.is_symlink()]
    assert sorted(os.readlink(p) for p in links) == sorted(p.name for p in _files())


def test_the_manifest_lists_the_real_files_never_a_link() -> None:
    import tomllib

    listed = tomllib.loads((ROOT / "addon.toml").read_text())["units"]["files"]
    assert sorted(Path(f).name for f in listed) == sorted(p.name for p in _files())
    for rel in listed:  # `systemctl link` refuses a link: "Refusing to operate on linked unit file"
        assert not (ROOT / rel).is_symlink(), rel


def _prepare(tmp_path: Path) -> Path:
    units = tmp_path / "home/.config/systemd/user"
    units.mkdir(parents=True)
    for name in OLD_ONLY_NEIGHBOURS:
        body = "[Unit]\nDescription=stand-in\n"
        if name.endswith(".service"):
            body += "[Service]\nExecStart=/bin/true\n"
        (units / name).write_text(body)
    return units


def _load(units: Path, names: list[str]) -> str:
    """What systemd's manager makes of `units`, loading every name in `names` through one target."""
    home = units.parents[2]
    (units / "zz-rename-check.target").write_text("[Unit]\nWants=" + " ".join(names) + "\n")
    (home / "run").mkdir(exist_ok=True, mode=0o700)
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "XDG_RUNTIME_DIR": str(home / "run"),
           "SYSTEMD_UNIT_PATH": f"{units}:/usr/lib/systemd/user",
           "SYSTEMD_LOG_LEVEL": "info"}
    command = [str(SYSTEMD), "--test", "--user", "--no-pager", "--unit=zz-rename-check.target"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    out = done.stdout + done.stderr
    assert re.search(r"(?:→|->) Unit zz-rename-check.target:", out), out[-2000:]
    return out


def _blocks(out: str) -> dict[str, str]:
    """Each loaded unit's dump, by the name it was loaded under."""
    parts = re.split(r"\n\t(?:→|->) Unit ([^\n:]+):\n", out)
    return dict(zip(parts[1::2], parts[2::2], strict=False))


def _not_loaded(out: str) -> list[str]:
    return re.findall(r"^((?:hai|pronis)[^:\s]*): Failed to load configuration", out, re.M)


def _link_old_names_absolute(units: Path) -> None:
    """The box after a pull, before the root's step: `hai-<x>` into the checkout's old-name link."""
    for unit in _files():
        old = _old(unit.name)
        (units / old).symlink_to(UNITS / old)
        if "@." in old:
            (units / _instance(old)).symlink_to(UNITS / old)


def _names() -> list[str]:
    return [_instance(p.name) for p in _files()]


@pytest.mark.skipif(not SYSTEMD.is_file(), reason="no systemd manager to load units")
def test_after_a_pull_every_unit_loads_once_by_its_old_name(tmp_path: Path) -> None:
    units = _prepare(tmp_path)
    _link_old_names_absolute(units)
    out = _load(units, [_old(n) for n in _names()])
    assert _not_loaded(out) == []
    blocks = _blocks(out)
    for name in _names():
        assert _old(name) in blocks, name
        assert name not in blocks, f"{name} loaded beside {_old(name)}: the file would run twice"


@pytest.mark.skipif(not SYSTEMD.is_file(), reason="no systemd manager to load units")
def test_after_the_root_step_each_unit_loads_once_under_both_names(tmp_path: Path) -> None:
    units = _prepare(tmp_path)
    for unit in _files():  # `systemctl link`, then the relative alias written over the old link
        (units / unit.name).symlink_to(unit)
        (units / _old(unit.name)).symlink_to(unit.name)
        if "@." in unit.name:
            (units / _instance(_old(unit.name))).symlink_to(unit.name)
    out = _load(units, _names() + [_old(n) for n in _names()])
    assert _not_loaded(out) == []
    blocks = _blocks(out)
    for name in _names():
        assert name in blocks, name
        assert _old(name) not in blocks, f"{_old(name)} was loaded as a second unit"
        assert f"Alias: {_old(name)}" in blocks[name], name


@pytest.mark.skipif(not SYSTEMD.is_file(), reason="no systemd manager to load units")
def test_a_pronis_link_beside_an_old_absolute_one_runs_the_file_twice(tmp_path: Path) -> None:
    """What the root's step prevents: the new name linked while the old link is left."""
    units = _prepare(tmp_path)
    _link_old_names_absolute(units)
    for unit in _files():
        (units / unit.name).symlink_to(unit)
    out = _load(units, _names() + [_old(n) for n in _names()])
    blocks = _blocks(out)
    assert all(n in blocks and _old(n) in blocks for n in _names())
