"""Silero VAD behind the `VAD` seam.

silero-vad's `VADIterator` is already the streaming shape we need: one fixed
window in, `{"start": ...}` / `{"end": ...}` or nothing out. This only converts
frames and maps its dict onto `VadEvent`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..audio import to_float
from ..interfaces import VadEvent

FRAME_SIZE_16K = 512  # what the model is trained on; 256 at 8 kHz


class SileroVAD:
    def __init__(
        self,
        iterator,
        frame_size: int = FRAME_SIZE_16K,
        as_tensor: Callable | None = None,
    ) -> None:
        self.iterator = iterator
        self.frame_size = frame_size
        self._as_tensor = as_tensor or _torch_tensor

    def reset(self) -> None:
        self.iterator.reset_states()

    def process(self, frame: Sequence[int]) -> VadEvent | None:
        result = self.iterator(self._as_tensor(to_float(frame)))
        if not result:
            return None
        if "start" in result:
            return VadEvent.SPEECH_START
        if "end" in result:
            return VadEvent.SPEECH_END
        return None


def _torch_tensor(samples):
    import torch

    return torch.tensor(samples, dtype=torch.float32)


def load(sample_rate: int = 16_000, threshold: float = 0.5, min_silence_ms: int = 100) -> SileroVAD:
    """Download-on-first-use: the ONNX/JIT model ships inside the wheel (~2 MB).

    `min_silence_ms` is how long a pause must last before it ends the speech.
    """
    from silero_vad import VADIterator, load_silero_vad

    model = load_silero_vad()
    iterator = VADIterator(
        model,
        threshold=threshold,
        sampling_rate=sample_rate,
        min_silence_duration_ms=min_silence_ms,
    )
    return SileroVAD(iterator, FRAME_SIZE_16K if sample_rate == 16_000 else 256)
