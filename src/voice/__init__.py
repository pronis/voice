"""Pronis voice sidecar: WAV in -> VAD -> STT -> chat gateway -> streaming TTS -> WAV out."""

from .audio import SAMPLE_RATE, frames, read_wav, write_wav
from .interfaces import AudioChunk, VadEvent
from .pipeline import Turn, VoicePipeline

__all__ = [
    "SAMPLE_RATE",
    "AudioChunk",
    "Turn",
    "VadEvent",
    "VoicePipeline",
    "frames",
    "read_wav",
    "write_wav",
]
