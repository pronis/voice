"""The browser spotter in web/ and the Python one must spot alike."""

import pathlib
import re

from pronis_voice.engines import sherpa_kws

WEB = pathlib.Path(__file__).resolve().parent.parent / "web"


def _const(name: str) -> str:
    match = re.search(rf"^export const {name} = (.+);$", (WEB / "wake.js").read_text(), re.M)
    assert match, f"wake.js exports no {name}"
    return match.group(1)


def test_the_browser_spotter_uses_the_measured_score_and_threshold():
    assert float(_const("SCORE")) == sherpa_kws.DEFAULT_SCORE
    assert float(_const("THRESHOLD")) == sherpa_kws.DEFAULT_THRESHOLD


def test_the_built_files_the_worker_loads_are_committed():
    worker = (WEB / "wake-worker.js").read_text()
    loaded = re.findall(r'"([\w.-]+\.js)"', worker)
    assert loaded, "the worker imports no scripts"
    for name in loaded + ["sherpa-onnx-wasm-kws-main.wasm", "sherpa-onnx-wasm-kws-main.data"]:
        assert (WEB / name).stat().st_size > 0, name
