#!/usr/bin/env python3
"""Download the real ASR weights this sidecar wraps, so a live check has something to run.

Until this is run, every test in `tests/` exercises stand-ins — 46 of them in
0.07s, which is the honest signature of a suite that has never seen a model.

Both engines are downloaded, because they are not alternatives:

- Parakeet TDT 0.6B v3 (ONNX INT8) is the batch transcriber. No CUDA on the
  loader path, a third of Whisper's size, several times faster on CPU, 25
  European languages.
- distil-small.en (faster-whisper / CTranslate2) is the interactive one, 99
  languages, and the fallback whenever Parakeet's language set is wrong.

Weights land in the HuggingFace cache (`HF_HOME`, default `~/.cache/huggingface`),
which is deliberately outside every Syncthing folder — the other box downloads its
own rather than pulling a gigabyte of regenerable binaries across the link.

The engines get their own environment, `.venv-live`, and this is not tidiness:
`.conductor-check` runs `uv sync --locked --all-extras`, which does not include
the `live` dependency-group, so uv removes those packages from whatever venv it
syncs. Sharing one venv means a gate run silently uninstalls ctranslate2 and
onnxruntime under a live check — measured 2026-09-08, mid-download.

    UV_PROJECT_ENVIRONMENT=.venv-live uv sync --group live
    UV_PROJECT_ENVIRONMENT=.venv-live uv run --group live python scripts/fetch_models.py
"""

from __future__ import annotations

import os
import pathlib
import sys

PARAKEET = "nemo-parakeet-tdt-0.6b-v3"
WHISPER = "distil-small.en"


def cache_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface"))


def synced_folders() -> list[pathlib.Path]:
    """Syncthing folder roots, read from its own config rather than assumed."""
    config = pathlib.Path.home() / ".local/state/syncthing/config.xml"
    if not config.is_file():
        return []
    import re

    return [pathlib.Path(p) for p in re.findall(r'<folder [^>]*path="([^"]+)"', config.read_text())]


def refuse_if_synced() -> None:
    """A gigabyte of regenerable weights must not enter a Syncthing folder."""
    root = cache_root().resolve()
    for folder in synced_folders():
        folder = folder.expanduser().resolve()
        if root == folder or folder in root.parents:
            sys.exit(f"REFUSED: the model cache {root} is inside the Syncthing folder {folder}")


def fetch_parakeet() -> str:
    import onnx_asr

    onnx_asr.load_model(PARAKEET, quantization="int8")
    return PARAKEET


def fetch_whisper() -> str:
    from faster_whisper import WhisperModel

    WhisperModel(WHISPER, device="cpu", compute_type="int8")
    return WHISPER


def main() -> int:
    refuse_if_synced()
    print(f"cache: {cache_root()}")
    for label, fetch in (("parakeet", fetch_parakeet), ("whisper", fetch_whisper)):
        print(f"[*] {label}", flush=True)
        print(f"    ready: {fetch()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
