"""The Pronis addon manifest names a unit file that exists and the wake service it runs."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_manifest_names_the_wake_unit_and_the_unit_runs_the_wake_service():
    manifest = tomllib.loads((ROOT / "addon.toml").read_text(encoding="utf-8"))
    assert manifest["id"] == "voice" and manifest["requires"] == {"apps": ["voice"]}
    assert manifest["units"]["files"] == ["units/pronis-wake.service"]
    unit = (ROOT / "units/pronis-wake.service").read_text(encoding="utf-8")
    # Still the old name: the root gpu.py reads GPU holders by this cmdline (F7b).
    assert "-m hai_voice --wake-service" in unit
