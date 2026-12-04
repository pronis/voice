"""The HAI OS addon manifest names a unit file that exists and the wake service it runs."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_manifest_names_the_wake_unit_and_the_unit_runs_the_wake_service():
    manifest = tomllib.loads((ROOT / "hai-addon.toml").read_text(encoding="utf-8"))
    assert manifest["id"] == "voice" and manifest["requires"] == {"apps": ["voice"]}
    assert manifest["units"]["files"] == ["units/hai-wake.service"]
    unit = (ROOT / "units/hai-wake.service").read_text(encoding="utf-8")
    assert "pronis_voice --wake-service" in unit
