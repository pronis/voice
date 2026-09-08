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

# The two streaming candidates from docs/STREAMING-OPTIONS.md, downloaded to be
# measured rather than adopted. Both are the small CPU variants: the 20M-parameter
# streaming Zipformer transducer (int8, ~40 MB of the three ONNX graphs) and Vosk's
# 40 MB small English model.
# Two sizes of the same architecture, because the smaller one turned out to be the
# finding: measured 2026-09-08, the 20M model returns an empty string for two of
# the three check sentences while the 70M one transcribes all three. One number
# for "streaming Zipformer" would have hidden that.
SHERPA = {
    "sherpa-20M": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
        "epoch-99-avg-1.int8.onnx",
    ),
    "sherpa-70M": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    ),
}
VOSK = "vosk-model-small-en-us-0.15"


def sherpa_patterns(stem: str) -> list[str]:
    return ["tokens.txt"] + [f"{part}-{stem}" for part in ("encoder", "decoder", "joiner")]


def cache_root() -> pathlib.Path:
    return pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface"))


def vosk_cache_root() -> pathlib.Path:
    """Where vosk unpacks a downloaded model. It has no HF_HOME equivalent."""
    return pathlib.Path.home() / ".cache/vosk"


def synced_folders() -> list[pathlib.Path]:
    """Syncthing folder roots, read from its own config rather than assumed."""
    config = pathlib.Path.home() / ".local/state/syncthing/config.xml"
    if not config.is_file():
        return []
    import re

    return [pathlib.Path(p) for p in re.findall(r'<folder [^>]*path="([^"]+)"', config.read_text())]


def refuse_if_synced() -> None:
    """A gigabyte of regenerable weights must not enter a Syncthing folder."""
    for root in (cache_root().resolve(), vosk_cache_root().resolve()):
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


def fetch_sherpa(repo: str, stem: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, allow_patterns=sherpa_patterns(stem))


def fetch_vosk() -> str:
    from vosk import Model

    # Model(model_name=...) downloads and unpacks into ~/.cache/vosk when absent
    # and reuses it when present; there is no download-only entry point.
    Model(model_name=VOSK)
    return str(vosk_cache_root() / VOSK)


def main() -> int:
    refuse_if_synced()
    print(f"cache: {cache_root()}")
    print(f"vosk cache: {vosk_cache_root()}")
    jobs = [("parakeet", fetch_parakeet), ("whisper", fetch_whisper)]
    jobs += [
        (label, lambda repo=repo, stem=stem: fetch_sherpa(repo, stem))
        for label, (repo, stem) in SHERPA.items()
    ]
    jobs.append(("vosk", fetch_vosk))
    for label, fetch in jobs:
        print(f"[*] {label}", flush=True)
        print(f"    ready: {fetch()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
