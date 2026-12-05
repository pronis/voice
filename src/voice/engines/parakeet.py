"""NVIDIA Parakeet TDT 0.6B v3 behind the `FileTranscriber` seam, ONNX INT8 on CPU.

Chosen over faster-whisper for the batch job because it needs no CUDA/cuDNN
libraries on the loader path, runs several times faster than Whisper on CPU and
is a third the size. `onnx-asr` gives it to us without the NeMo toolkit: the
package is numpy + onnxruntime and nothing else.

The model covers 25 European languages, not Whisper's 99, and it auto-detects
rather than taking a language hint — so an out-of-set language comes back as
confident-looking nonsense unless the decoder's own log-probabilities are read.
`with_timestamps()` is what exposes them, which is why it is not optional here.
"""

from __future__ import annotations

import math
import pathlib

from ..interfaces import Transcript

DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v3"
DEFAULT_QUANTIZATION = "int8"

# onnx-asr reads PCM WAV itself; every other container has to arrive as a numpy
# array, and voice notes are .opus/.m4a far more often than .wav.
NATIVE_SUFFIXES = frozenset({".wav"})


def confidence_of(logprobs) -> float:
    """Mean per-token probability. Nothing decoded is no confidence, not full confidence."""
    if not logprobs:
        return 0.0
    return math.exp(sum(logprobs) / len(logprobs))


class ParakeetTranscriber:
    """Wraps an `onnx_asr` model already put in timestamped mode."""

    def __init__(self, model, read_audio=None) -> None:
        self.model = model
        self.read_audio = read_audio

    def transcribe_file(self, path: str) -> Transcript:
        if pathlib.Path(path).suffix.lower() in NATIVE_SUFFIXES or self.read_audio is None:
            result = self.model.recognize(str(path))
        else:
            waveform, rate = self.read_audio(str(path))
            result = self.model.recognize(waveform, sample_rate=rate, channel="mean")
        return Transcript(
            text=(result.text or "").strip(), confidence=confidence_of(result.logprobs)
        )


def _soundfile_reader():
    """A decoder for the containers libsndfile handles (ogg/opus/flac/mp3), if present."""
    try:
        import soundfile
    except ImportError:
        return None

    def read(path: str):
        waveform, rate = soundfile.read(path, dtype="float32")
        return waveform, rate

    return read


def load(
    model_name: str = DEFAULT_MODEL, quantization: str | None = DEFAULT_QUANTIZATION
) -> ParakeetTranscriber:
    """First call downloads ~670 MB of ONNX weights to the HuggingFace cache (CC-BY-4.0)."""
    import onnx_asr

    model = onnx_asr.load_model(model_name, quantization=quantization).with_timestamps()
    return ParakeetTranscriber(model, read_audio=_soundfile_reader())
