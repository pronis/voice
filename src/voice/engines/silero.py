"""Silero VAD behind the `VAD` seam, on the ONNX model and without PyTorch.

The `silero-vad` package imports torch even to run its ONNX model, and torch holds
about 200 MB in a listener that stays on all day. So only the model file is taken
from the package, and its two small wrappers (`OnnxWrapper`, `VADIterator`) are
restated here. `scripts/vad_check.py` holds this against the package's own torch
model on real recordings: run it after a `silero-vad` upgrade.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.util import find_spec
from pathlib import Path

from ..audio import SAMPLE_RATE, to_float
from ..interfaces import VadEvent

FRAME_SIZE_16K = 512  # what the model is trained on
CONTEXT_16K = 64  # the end of the window before, which the model reads in front of each one
#: How far under the threshold a window must fall to count as silence, as `VADIterator` has it.
SLACK = 0.15


class SileroVAD:
    """`model` gives one window's probability of speech; this turns those into events."""

    def __init__(
        self,
        model: Callable[[Sequence[float]], float],
        threshold: float = 0.5,
        min_silence_ms: int = 100,
    ) -> None:
        self.model = model
        self.threshold = threshold
        self.frame_size = FRAME_SIZE_16K
        self._min_silence = SAMPLE_RATE * min_silence_ms / 1000
        self._speaking = False
        self._silence: int | None = None  # samples since speech last stopped

    def reset(self) -> None:
        self.model.reset()
        self._speaking, self._silence = False, None

    def process(self, frame: Sequence[int]) -> VadEvent | None:
        probability = self.model(to_float(frame))
        if self._silence is not None:
            self._silence += len(frame)
        if probability >= self.threshold:
            self._silence = None
            if not self._speaking:
                self._speaking = True
                return VadEvent.SPEECH_START
        elif self._speaking and probability < self.threshold - SLACK:
            if self._silence is None:
                self._silence = 0
            if self._silence >= self._min_silence:
                self._speaking, self._silence = False, None
                return VadEvent.SPEECH_END
        return None


class OnnxModel:
    """The recurrent network: its state and the last samples carry from window to window."""

    def __init__(self, path: Path) -> None:
        import numpy
        import onnxruntime

        self._np = numpy
        options = onnxruntime.SessionOptions()
        # A window is a fifth of a millisecond of work: more threads only spin.
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._rate = numpy.array(SAMPLE_RATE, dtype=numpy.int64)
        self.reset()

    def reset(self) -> None:
        self._state = self._np.zeros((2, 1, 128), dtype=self._np.float32)
        self._context = self._np.zeros((1, CONTEXT_16K), dtype=self._np.float32)

    def __call__(self, samples: Sequence[float]) -> float:
        # The network takes any length and answers nonsense for a wrong one.
        if len(samples) != FRAME_SIZE_16K:
            raise ValueError(f"Silero reads {FRAME_SIZE_16K} samples at a time, got {len(samples)}")
        window = self._np.asarray(samples, dtype=self._np.float32).reshape(1, -1)
        window = self._np.concatenate([self._context, window], axis=1)
        [probability], self._state = self._session.run(
            None, {"input": window, "state": self._state, "sr": self._rate}
        )
        self._context = window[:, -CONTEXT_16K:]
        return float(probability[0])


def load(sample_rate: int = SAMPLE_RATE, threshold: float = 0.5,
         min_silence_ms: int = 100) -> SileroVAD:
    """The model file ships inside the `silero-vad` wheel (~2 MB): nothing to download.

    `min_silence_ms` is how long a pause must last before it ends the speech.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Silero is wired for {SAMPLE_RATE} Hz here, got {sample_rate}")
    # `find_spec` finds the package without importing it, which would load torch.
    package = find_spec("silero_vad")
    if package is None or not package.submodule_search_locations:
        raise ModuleNotFoundError(
            "silero-vad is in the `live` dependency group. Install it with: "
            "UV_PROJECT_ENVIRONMENT=.venv-live uv sync --group live --group stt"
        )
    model = Path(package.submodule_search_locations[0]) / "data" / "silero_vad.onnx"
    return SileroVAD(OnnxModel(model), threshold, min_silence_ms)
