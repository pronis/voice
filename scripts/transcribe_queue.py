#!/usr/bin/env python3
"""Entrypoint for the hai-os background job `voice-transcribe` (BG3 manifest, idle-triggered).

BG3 subprocess-invokes this inside hai-voice's own venv and never imports it, so the
job's heavy dependencies (onnx-asr, onnxruntime) stay out of `background/`'s
stdlib-only environment. Run it by hand exactly the same way — see `README.md`.
"""

import pathlib
import sys

# Runnable straight from a checkout, not only from an installed venv: BG3 invokes
# this by path, and a job that needs `pip install -e .` first is a job that silently
# never runs.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from pronis_voice.transcribe_queue import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
