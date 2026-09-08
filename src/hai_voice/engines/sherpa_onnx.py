"""sherpa-onnx's streaming Zipformer transducer behind the `StreamingTranscriber` seam.

A genuinely incremental online transducer: audio goes in frame by frame and the
hypothesis is queryable at any point, rather than a batch decoder re-run over a
growing buffer. Apache-2.0, ONNX Runtime, CPU only — no GPU contention with a
local LLM. Measured on this machine 2026-09-08 (`docs/STREAMING-OPTIONS.md`):
first partial 54 ms, RTFx 15.5.

It is the *live* decoder, not a replacement for either batch engine. On the same
three check sentences where Parakeet and Whisper both score 1.00 it scores
0.67–0.91, and it is English-only. Voice notes stay with `parakeet.py`; the
final transcript of a turn stays with `whisper.py`.

The 70M checkpoint, not the 20M one of the same architecture: measured the same
day, the 20M model returns an empty string for one of the three sentences. Half
the speed at 16x real time is a cost worth paying for a model that hears.

Endpointing is deliberately left off. sherpa-onnx can find utterance boundaries
itself (`enable_endpoint_detection`, `is_endpoint`, `recognizer.reset`), but
hai-voice's `VAD` already owns them and drives the pipeline; a second opinion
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

# The 70M streaming Zipformer, int8 ONNX (~130 MB of graphs). Same identifiers as
# scripts/fetch_models.py and scripts/live_asr_check.py, which is what already
# downloaded these weights.
REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"
CHECKPOINT = "epoch-99-avg-1-chunk-16-left-128.int8.onnx"

# sherpa-onnx's own documented recipe for the end of a stream: the encoder needs
# right context the last real frame does not have, so the tail is only decoded
# once padding has pushed it through. This is why `finish()` exists at all.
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
) -> SherpaStreamingTranscriber:
    """First call downloads the four int8 graphs to the HuggingFace cache (~130 MB).

    `local_files_only` is for a check that must report a missing model as an
    absence rather than stall on a download.
    """
    try:
        import sherpa_onnx
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise ImportError(f"{error}. {INSTALL_HINT}") from error

    def weight(name: str) -> str:
        return hf_hub_download(REPO, name, local_files_only=local_files_only)

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=weight("tokens.txt"),
        encoder=weight(f"encoder-{CHECKPOINT}"),
        decoder=weight(f"decoder-{CHECKPOINT}"),
        joiner=weight(f"joiner-{CHECKPOINT}"),
        num_threads=num_threads,
        sample_rate=rate,
        provider="cpu",
        # The VAD owns utterance boundaries. Off is already the default; it is
        # written out because it is a decision, not an omission.
        enable_endpoint_detection=False,
    )
    return SherpaStreamingTranscriber(recognizer, rate=rate)
