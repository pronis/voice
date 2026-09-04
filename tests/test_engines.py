"""The adapters, driven by stand-ins for the models they wrap.

The models themselves are a review-day download; what has to be right here is
the conversion at each seam, and that is what these exercise.
"""

import math
from array import array
from types import SimpleNamespace

import pytest

from hai_voice.audio import read_wav, wav_bytes
from hai_voice.engines.kokoro import KOKORO_RATE, KokoroSynthesizer, ToneSynthesizer
from hai_voice.engines.parakeet import ParakeetTranscriber, confidence_of
from hai_voice.engines.silero import FRAME_SIZE_16K, SileroVAD
from hai_voice.engines.whisper import FasterWhisperTranscriber
from hai_voice.interfaces import VadEvent


class FakeVadIterator:
    """Stands in for silero_vad.VADIterator: a dict per window, or nothing."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []
        self.resets = 0

    def reset_states(self):
        self.resets += 1

    def __call__(self, chunk):
        self.calls.append(chunk)
        return self.results.pop(0) if self.results else None


def test_silero_adapter_maps_dicts_onto_events():
    iterator = FakeVadIterator([None, {"start": 0.5}, {}, {"end": 1.5}])
    vad = SileroVAD(iterator, as_tensor=list)
    frame = array("h", [1_000] * FRAME_SIZE_16K)

    assert vad.frame_size == FRAME_SIZE_16K
    assert [vad.process(frame) for _ in range(4)] == [
        None, VadEvent.SPEECH_START, None, VadEvent.SPEECH_END
    ]
    vad.reset()
    assert iterator.resets == 1


def test_silero_adapter_hands_over_normalized_floats():
    iterator = FakeVadIterator([])
    SileroVAD(iterator, as_tensor=list).process(array("h", [32_767, -32_768, 0]))
    chunk = iterator.calls[0]
    assert len(chunk) == 3
    assert all(-1.0 <= value <= 1.0 for value in chunk)
    assert abs(chunk[0] - 1.0) < 1e-4


class FakeWhisperModel:
    def __init__(self, texts):
        self.texts = texts
        self.audio = None
        self.kwargs = None

    def transcribe(self, audio, **kwargs):
        self.audio = audio.read()
        self.kwargs = kwargs
        segments = [type("Segment", (), {"text": text})() for text in self.texts]
        return iter(segments), {"language": "en"}


def test_whisper_adapter_joins_segments_and_sends_a_wav(utterance_wav):
    samples, rate = read_wav(utterance_wav)
    model = FakeWhisperModel([" what time ", " is it "])
    transcriber = FasterWhisperTranscriber(model, language="en", beam_size=2)

    assert transcriber.transcribe(samples, rate) == "what time is it"
    assert model.audio == wav_bytes(samples, rate)
    assert model.kwargs == {"language": "en", "beam_size": 2}


def test_whisper_adapter_short_circuits_on_empty_audio():
    model = FakeWhisperModel(["never"])
    assert FasterWhisperTranscriber(model).transcribe(array("h"), 16_000) == ""
    assert model.audio is None


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeKPipeline:
    """Stands in for kokoro.KPipeline: a result per phrase, `.audio` at 24 kHz."""

    def __init__(self, phrases):
        self.phrases = phrases
        self.calls = []

    def __call__(self, text, voice):
        self.calls.append((text, voice))
        for values in self.phrases:
            yield type("Result", (), {"audio": FakeTensor(values)})()


def test_kokoro_adapter_streams_pcm16_chunks_at_24k():
    pipeline = FakeKPipeline([[0.0, 1.0], [-1.0, 0.5]])
    chunks = list(KokoroSynthesizer(pipeline, voice="af_heart").stream("hello there"))

    assert pipeline.calls == [("hello there", "af_heart")]
    assert [chunk.rate for chunk in chunks] == [KOKORO_RATE, KOKORO_RATE]
    assert list(chunks[0].samples) == [0, 32_767]
    assert list(chunks[1].samples) == [-32_767, 16_384]


def test_kokoro_adapter_says_nothing_for_empty_text():
    pipeline = FakeKPipeline([[1.0]])
    assert list(KokoroSynthesizer(pipeline).stream("   ")) == []
    assert pipeline.calls == []


def test_tone_synthesizer_yields_one_chunk_per_word():
    chunks = list(ToneSynthesizer(samples_per_word=8).stream("one two three"))
    assert [len(chunk) for chunk in chunks] == [8, 8, 8]


class FakeParakeetModel:
    """Stands in for `onnx_asr.load_model(...).with_timestamps()`."""

    def __init__(self, text, logprobs):
        self.result = SimpleNamespace(text=text, logprobs=logprobs, tokens=None, timestamps=None)
        self.calls = []

    def recognize(self, waveform, **kwargs):
        self.calls.append((waveform, kwargs))
        return self.result


def test_parakeet_adapter_hands_a_wav_path_straight_over(tmp_path):
    model = FakeParakeetModel("  See you Saturday. ", [-0.05, -0.1])
    path = tmp_path / "voice.wav"
    path.write_bytes(wav_bytes(array("h", [0] * 16)))

    transcript = ParakeetTranscriber(model, read_audio=lambda p: ([], 48_000)).transcribe_file(
        str(path)
    )

    assert model.calls == [(str(path), {})]
    assert transcript.text == "See you Saturday."
    assert transcript.confidence == pytest.approx(math.exp(-0.075))


def test_parakeet_adapter_decodes_containers_onnx_asr_cannot_read(tmp_path):
    model = FakeParakeetModel("bonjour", [-0.2])
    path = tmp_path / "voice.opus"

    ParakeetTranscriber(model, read_audio=lambda p: ([0.0, 0.5], 48_000)).transcribe_file(str(path))

    waveform, kwargs = model.calls[0]
    assert waveform == [0.0, 0.5]
    assert kwargs == {"sample_rate": 48_000, "channel": "mean"}


def test_parakeet_confidence_is_zero_when_nothing_was_decoded():
    assert confidence_of([]) == 0.0
    assert confidence_of(None) == 0.0
