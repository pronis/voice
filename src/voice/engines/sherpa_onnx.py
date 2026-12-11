"""sherpa-onnx's streaming transducer behind the `StreamingTranscriber` seam.

A genuinely incremental online transducer: audio goes in frame by frame and the
hypothesis is queryable at any point, rather than a batch decoder re-run over a
growing buffer. Apache-2.0, ONNX Runtime, CPU only — no GPU contention with a
local LLM.

The model is Nemotron Speech Streaming 0.6B (int8, 560 ms chunk), and the reason
it is a 0.6B model is the whole point of this file: a partial the owner cannot
trust is a partial he reads twice. Measured here 2026-09-11 against the three
`scripts/live_asr_check.py` sentences, where the batch engines score 1.00:

    streaming Zipformer 70M   0.67 / 0.75 / 0.91   first partial ~50 ms
    Nemotron 0.6B 560 ms      1.00 / 1.00 / 1.00   first partial ~260 ms

So the live text now says what the final transcript will say, at a quarter of a
second rather than a twentieth. It is still the *live* decoder and not a
replacement for either batch engine: it is English-only, voice notes stay with
`parakeet.py`, and the final transcript of a turn stays with `whisper.py`,
which is also what corrects a partial that ended mid-word.

The 560 ms chunk, not the 160 ms one of the same model: measured the same day
the 160 ms variant scores the same 1.00 but decodes at 1.6x real time instead of
4.5x and takes 618 ms to its first partial rather than 260 — more encoder passes
for the same words, which is slower on both axes at once.

Endpointing is deliberately left off. sherpa-onnx can find utterance boundaries
itself (`enable_endpoint_detection`, `is_endpoint`, `recognizer.reset`), but
voice's `VAD` already owns them and drives the pipeline; a second opinion
would reset the decoder mid-utterance against the caller's wishes. The default
is off and this module never turns it on and never asks.

sherpa-onnx lives in the non-default `live` dependency group, so the import is
inside `load()` — `.conductor-check` runs `uv sync --locked --all-extras`, which
uninstalls it, and a module-level import would take the whole test suite down
with it.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..audio import SAMPLE_RATE, to_float
from ..pronis_env import env

# The two models this wraps, by the same identifiers as scripts/fetch_models.py
# and scripts/live_asr_check.py, which is what downloaded the weights. The second
# element is a filename template because the repos disagree about naming:
# Nemotron ships `encoder.int8.onnx`, the Zipformer `encoder-epoch-99-…`.
MODELS = {
    "nemotron-0.6b": (
        "csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25",
        "{part}.int8.onnx",
    ),
    "zipformer-70m": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "{part}-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    ),
}
#: Accuracy by default, and the escape hatch for the box that cannot afford it:
#: the 0.6B model is ~700 MB of graphs, 957 MB resident and 2.8s from process
#: start to its first decode, measured here 2026-09-11. The Zipformer is a
#: fraction of all three and hears a fraction of the words. Set
#: `PRONIS_VOICE_STREAM_MODEL=zipformer-70m` on a machine where a gigabyte during a
#: recording is what pushes the local model out of memory.
DEFAULT_MODEL = "nemotron-0.6b"

# sherpa-onnx's own documented recipe for the end of a stream: the encoder needs
# right context the last real frame does not have, so the tail is only decoded
# once padding has pushed it through. This is why `finish()` exists at all.
# Still 0.4s under the 0.6B model with its 560 ms chunk, measured 2026-09-11 on
# an utterance clipped at its last loud frame: 0.0 loses the closing words
# ("…on the way home"), 0.2 already recovers them ("…home from work"), and 0.4
# is that with room. A chunk-length argument for raising it is wrong — the
# padding only has to push the last frame through, not fill a chunk.
TAIL_PADDING_SECONDS = 0.4

INSTALL_HINT = (
    "sherpa-onnx is in the `live` dependency group, not the default one. Install it with: "
    "UV_PROJECT_ENVIRONMENT=.venv-live uv sync --group live"
)


def grown(shown: str, result: str) -> str | None:
    """The partial worth showing next, or `None` when there is nothing new.

    The seam promises the caller a transcript that only grows, and a beam search
    promises no such thing: sherpa's `get_result` can come back shorter than the
    one before it when a hypothesis is revised. A shrink is suppressed — the
    caller keeps the longer text it was already shown — because a partial that
    retreats mid-word reads as a bug to whoever is watching it appear.
    """
    result = result.strip()
    return result if len(result) > len(shown) else None


class SherpaStreamingTranscriber:
    """Wraps a built `sherpa_onnx.OnlineRecognizer`. One instance serves many turns."""

    def __init__(self, recognizer, rate: int = SAMPLE_RATE) -> None:
        self.recognizer = recognizer
        self.rate = rate
        self.reset()

    def reset(self) -> None:
        """A fresh stream is the reset: the recogniser's state lives in the stream."""
        self.stream = self.recognizer.create_stream()
        self.shown = ""
        self.ended = False

    def accept_frame(self, frame: Sequence[int]) -> str | None:
        if self.ended:
            raise RuntimeError("accept_frame after finish() — call reset() to start a turn")
        self.stream.accept_waveform(self.rate, to_float(frame))
        return self._decode()

    def finish(self) -> str | None:
        """Pad, drain, and hand back the final transcript. Idempotent, and no reset."""
        if not self.ended:
            self.stream.accept_waveform(self.rate, [0.0] * int(self.rate * TAIL_PADDING_SECONDS))
            self.stream.input_finished()
            self.ended = True
            self._decode()
        return self.shown or None

    def _decode(self) -> str | None:
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        partial = grown(self.shown, self.recognizer.get_result(self.stream))
        if partial is not None:
            self.shown = partial
        return partial


def load(
    rate: int = SAMPLE_RATE,
    num_threads: int = 2,
    local_files_only: bool = False,
    model: str | None = None,
) -> SherpaStreamingTranscriber:
    """First call downloads the four int8 graphs to the HuggingFace cache (~700 MB).

    `local_files_only` is for a check that must report a missing model as an
    absence rather than stall on a download. `model` names a key of `MODELS`,
    defaulting to `PRONIS_VOICE_STREAM_MODEL` and then to `DEFAULT_MODEL`.
    """
    # Before the import, so a misspelled name is answered with the list of real
    # ones rather than with whatever the environment happens to be missing.
    name = model or env("HAI_VOICE_STREAM_MODEL") or DEFAULT_MODEL
    if name not in MODELS:
        raise ValueError(f"unknown streaming model {name!r} — one of {sorted(MODELS)}")
    repo, names = MODELS[name]

    try:
        import sherpa_onnx
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError(f"{error}. {INSTALL_HINT}") from error

    def weight(name: str) -> str:
        return hf_hub_download(repo, name, local_files_only=local_files_only)

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=weight("tokens.txt"),
        encoder=weight(names.format(part="encoder")),
        decoder=weight(names.format(part="decoder")),
        joiner=weight(names.format(part="joiner")),
        num_threads=num_threads,
        sample_rate=rate,
        provider="cpu",
        # The VAD owns utterance boundaries. Off is already the default; it is
        # written out because it is a decision, not an omission.
        enable_endpoint_detection=False,
    )
    return SherpaStreamingTranscriber(recognizer, rate=rate)
