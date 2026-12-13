"""sherpa-onnx open-vocabulary keyword spotting behind the `WakeWord` seam.

The spotter is a tiny streaming speech recogniser (a 3.3M-parameter Zipformer
trained on GigaSpeech) whose decoder may only emit the phrases it was given, so
the wake phrase is plain text: no training run, and changing it is a flag.
Model and code are Apache-2.0, which is why this replaced the openWakeWord plan
(D.3): openWakeWord's pre-trained phrase models are CC-BY-NC-SA.

Measured 2026-11-14 on my-laptop, Kokoro voices with a noise floor, not
a microphone: three "hey jarvis" sentences in four voices, each started at 30
lead-in offsets (0.5-1.6 s), and six near-misses ("hey Travis", "Jarvis Cocker",
"the harvest") at 5 offsets each.

    score 1.0 threshold 0.25 (sherpa's own)   recall 85%   false 0/120
    score 2.0 threshold 0.10 (the default)    recall 91%   false 0/120
    score 2.0 threshold 0.05 8 paths          recall 92%   false 2/120

Recall depends on where the phrase falls against the encoder's chunks: one clip
fired at a 0.5 s lead-in and missed at 1.0 s. A miss is therefore "say it
again", not "never works". The fp32 graphs scored the same as int8. Spotting
costs ~3% of one core (real-time factor 0.027). A real room and the laptop's
DMIC are what set the threshold; synthetic speech is the easy case.

A hit lands 0.35-0.9 s after the phrase ends, so words spoken straight on can
be lost before the VAD is listening (README, "Leave a beat"). The keyword
timestamps cannot place the phrase in the audio: on a long stream they count
from an origin sherpa moves on its own (0.3-0.6 s before the phrase, measured).

sherpa-onnx and sentencepiece live in the non-default `live` group, so both
imports are inside `load()`, like every engine here.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable, Sequence

from ..audio import SAMPLE_RATE, to_float

MODEL = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
# The k2-fsa project's own release, not a HuggingFace mirror: no mirror of this
# model is published by its authors.
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{MODEL}.tar.bz2"
GRAPH = "{part}-epoch-12-avg-2-chunk-16-left-64.int8.onnx"

DEFAULT_PHRASE = "hey jarvis"
#: A higher threshold or a lower score fires less often; sherpa's own are 0.25 / 1.0.
DEFAULT_THRESHOLD = 0.1
DEFAULT_SCORE = 2.0

INSTALL_HINT = (
    "sherpa-onnx and sentencepiece are in the `live` dependency group. Install them with: "
    "UV_PROJECT_ENVIRONMENT=.venv-live uv sync --group live --group stt"
)


def keyword_line(phrase: str, encode: Callable[[str], list[str]]) -> str:
    """One line of sherpa's keywords file: the phrase's BPE pieces, then `@label`.

    The model's vocabulary is upper case, so the phrase is too; the label is what
    `get_result` hands back, which is how a detection is told from silence.
    """
    words = phrase.upper().split()
    if not words:
        raise ValueError("the wake phrase is empty")
    return f"{' '.join(encode(' '.join(words)))} @{'_'.join(words)}"


class SherpaWakeWord:
    """Wraps a built `sherpa_onnx.KeywordSpotter`. One instance serves many turns."""

    def __init__(self, spotter, rate: int = SAMPLE_RATE) -> None:
        self.spotter = spotter
        self.rate = rate
        self.reset()

    def reset(self) -> None:
        self.stream = self.spotter.create_stream()

    def detect(self, frame: Sequence[int]) -> bool:
        self.stream.accept_waveform(self.rate, to_float(frame))
        while self.spotter.is_ready(self.stream):
            self.spotter.decode_stream(self.stream)
            if self.spotter.get_result(self.stream):
                # sherpa's documented step after a hit: without it the same
                # keyword is reported again on the next decode.
                self.spotter.reset_stream(self.stream)
                return True
        return False


def _roots() -> tuple[pathlib.Path, pathlib.Path]:
    """The cache folder under its new name and under the old one, read when called."""
    base = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache")
    return base / "pronis" / "voice", base / "hai-voice"


def cache_dir() -> pathlib.Path:
    """Where a download goes: the new folder when it exists (a link counts), else the old one
    when it exists (a box that has not run setup holds its models there), else the new one."""
    new, old = _roots()
    return old if not os.path.lexists(new) and os.path.lexists(old) else new


def fetch_model(root: pathlib.Path | None = None) -> pathlib.Path:
    """The model directory, downloading and unpacking it (~20 MB) on first use.

    Unpacked beside its final place and renamed in, so an interrupted download
    leaves no half-model that a later run would take for a whole one.
    """
    if root is None:
        # Picked per model: a model already unpacked in either folder is the one used, so a
        # half-moved box never downloads 20 MB again beside the 2 GB it has.
        for folder in _roots():
            if (folder / MODEL / "tokens.txt").exists():
                return folder / MODEL
        root = cache_dir()
    target = root / MODEL
    if (target / "tokens.txt").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        archive = pathlib.Path(scratch) / "model.tar.bz2"
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
        os.replace(pathlib.Path(scratch) / MODEL, target)
    return target


def load(
    phrase: str = DEFAULT_PHRASE,
    threshold: float = DEFAULT_THRESHOLD,
    score: float = DEFAULT_SCORE,
    rate: int = SAMPLE_RATE,
    model_dir: pathlib.Path | None = None,
) -> SherpaWakeWord:
    try:
        import sentencepiece
        import sherpa_onnx
    except ImportError as error:
        raise ImportError(f"{error}. {INSTALL_HINT}") from error

    model = model_dir or fetch_model()
    bpe = sentencepiece.SentencePieceProcessor(model_file=str(model / "bpe.model"))
    line = keyword_line(phrase, lambda text: bpe.encode(text, out_type=str))

    # The spotter reads the keywords file once, while it is built; a private temp
    # file keeps two processes with different phrases from reading each other's.
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as keywords:
        keywords.write(line + "\n")
        keywords.flush()
        spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(model / "tokens.txt"),
            encoder=str(model / GRAPH.format(part="encoder")),
            decoder=str(model / GRAPH.format(part="decoder")),
            joiner=str(model / GRAPH.format(part="joiner")),
            keywords_file=keywords.name,
            num_threads=1,
            sample_rate=rate,
            keywords_score=score,
            keywords_threshold=threshold,
            provider="cpu",
        )
    return SherpaWakeWord(spotter, rate=rate)
