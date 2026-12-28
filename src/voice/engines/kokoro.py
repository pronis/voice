"""Kokoro behind the `Synthesizer` seam.

`KPipeline` is already a generator — it yields one result per phrase at 24 kHz —
so cancelling a barge-in is just closing it, which is what the pipeline does.
"""

from __future__ import annotations

from collections.abc import Iterator

from ..audio import SAMPLE_RATE, from_float
from ..interfaces import AudioChunk

KOKORO_RATE = 24_000
DEFAULT_VOICE = "af_heart"


class KokoroSynthesizer:
    def __init__(self, pipeline, voice: str = DEFAULT_VOICE, rate: int = KOKORO_RATE) -> None:
        self.pipeline = pipeline
        self.voice = voice
        self.rate = rate

    def stream(self, text: str) -> Iterator[AudioChunk]:
        if not text.strip():
            return
        for result in self.pipeline(text, voice=self.voice):
            audio = getattr(result, "audio", result)
            if audio is None:
                continue
            yield AudioChunk(from_float(audio.tolist()), self.rate)


class ToneSynthesizer:
    """A TTS stand-in: one chunk per word, so a test can interrupt between words."""

    def __init__(self, rate: int = SAMPLE_RATE, samples_per_word: int = 4_000) -> None:
        self.rate = rate
        self.samples_per_word = samples_per_word
        self.closed = False

    def stream(self, text: str) -> Iterator[AudioChunk]:
        try:
            for index, _word in enumerate(text.split()):
                level = 1_000 * (index + 1)
                yield AudioChunk([level] * self.samples_per_word, self.rate)
        finally:
            self.closed = True


def load(lang_code: str = "a", voice: str = DEFAULT_VOICE, device: str = "cpu"):
    """First call downloads the Kokoro-82M weights (~330 MB) and the voice to the HuggingFace
    cache. The voice is fetched here, not on the first phrase: Talk speaks offline, so a
    voice missing from the cache then is a reply with no sound."""
    if device == "cpu":
        # spaCy's thinc calls torch.cuda.device_count() and is_available() at import,
        # and each opens the NVIDIA device, waking a suspended card for a CPU voice.
        # transformers asks is_current_stream_capturing() on every phrase, which runs
        # cuInit. CUDA_VISIBLE_DEVICES="" does not stop the open (strace, 2026-10-16).
        import torch

        # More threads speak barely sooner for seven times the CPU: two sentences took
        # 17.7 CPU s in 17.9 s on one, 124 CPU s in 15.0 s on ten (2026-12-28, 12 cores).
        torch.set_num_threads(1)
        torch.cuda.is_available = lambda: False
        torch.cuda.device_count = lambda: 0
        torch.cuda.is_current_stream_capturing = lambda: False
    from kokoro import KPipeline

    pipeline = KPipeline(lang_code=lang_code, device=device)
    pipeline.load_voice(voice)
    return KokoroSynthesizer(pipeline, voice=voice)
