"""The adapters, driven by stand-ins for the models they wrap.

The models themselves are a review-day download; what has to be right here is
the conversion at each seam, and that is what these exercise.
"""

import importlib
import math
import sys
from array import array
from types import SimpleNamespace

import pytest

from voice.audio import read_wav, wav_bytes
from voice.engines import sherpa_onnx as sherpa
from voice.engines.kokoro import KOKORO_RATE, KokoroSynthesizer, ToneSynthesizer
from voice.engines.parakeet import ParakeetTranscriber, confidence_of
from voice.engines.silero import FRAME_SIZE_16K, SileroVAD
from voice.engines.whisper import FasterWhisperTranscriber
from voice.interfaces import StreamingTranscriber, VadEvent


class ScriptedModel:
    """Stands in for the ONNX model: the probability of speech, one per window."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, samples):
        self.calls.append(samples)
        return self.probabilities.pop(0)


START, END = VadEvent.SPEECH_START, VadEvent.SPEECH_END
WINDOW = array("h", [1_000] * FRAME_SIZE_16K)


def test_silero_starts_on_speech_and_ends_after_the_silence_it_was_given():
    # 100 ms is 1600 samples: the end falls on the fourth further window after the first quiet one.
    model = ScriptedModel([0.1, 0.5, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    vad = SileroVAD(model, min_silence_ms=100)

    assert vad.frame_size == FRAME_SIZE_16K
    events = [vad.process(WINDOW) for _ in range(9)]
    assert events == [None, START, None, None, None, None, None, END, None]


def test_silero_a_dip_is_neither_speech_nor_silence_and_speech_restarts_the_wait():
    """0.35 to 0.5 leaves a talk as it is (0.15 of slack), and one loud window clears the wait."""
    model = ScriptedModel([0.9, 0.36, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
    vad = SileroVAD(model, min_silence_ms=100)
    assert [vad.process(WINDOW) for _ in range(11)] == [START] + [None] * 9 + [END]


def test_silero_reset_forgets_the_talk_and_the_models_state():
    model = ScriptedModel([0.9, 0.9])
    vad = SileroVAD(model)
    assert vad.process(WINDOW) is START
    vad.reset()
    assert model.resets == 1
    assert vad.process(WINDOW) is START


def test_silero_model_carries_its_state_and_context_from_window_to_window(monkeypatch, tmp_path):
    """The network is recurrent and reads the last 64 samples again: with either dropped it
    still answers, only worse. The runtime is a stand-in, the arrays are real."""
    np = importlib.import_module("numpy")
    (tmp_path / "silero_vad" / "data").mkdir(parents=True)
    (tmp_path / "silero_vad" / "__init__.py").write_text("raise ImportError('loads torch')")
    (tmp_path / "silero_vad" / "data" / "silero_vad.onnx").write_bytes(b"")
    monkeypatch.syspath_prepend(str(tmp_path))
    runs, opened = [], {}

    class Session:
        def __init__(self, path, sess_options, providers):
            opened.update(path=path, threads=(sess_options.intra_op_num_threads,
                                              sess_options.inter_op_num_threads))

        def run(self, _outputs, inputs):
            runs.append(inputs)
            return np.array([[0.25]], dtype=np.float32), inputs["state"] + 1

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        InferenceSession=Session, SessionOptions=SimpleNamespace))
    from voice.engines import silero

    model = silero.load().model
    assert opened == {"path": str(tmp_path / "silero_vad" / "data" / "silero_vad.onnx"),
                      "threads": (1, 1)}
    first = [n / 1000 for n in range(FRAME_SIZE_16K)]
    assert model(first) == 0.25
    model([0.0] * FRAME_SIZE_16K)
    model.reset()
    model(first)
    assert [run["input"].shape for run in runs] == [(1, 64 + FRAME_SIZE_16K)] * 3
    assert [float(run["state"].max()) for run in runs] == [0.0, 1.0, 0.0]
    assert np.allclose(runs[1]["input"][0, :64], first[-64:])
    assert not runs[0]["input"][0, :64].any() and not runs[2]["input"][0, :64].any()
    with pytest.raises(ValueError, match="512 samples"):
        model([0.0] * 100)


def test_silero_hands_over_normalized_floats():
    model = ScriptedModel([0.1])
    SileroVAD(model).process(array("h", [32_767, -32_768, 0]))
    chunk = model.calls[0]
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
    assert model.kwargs == {"language": "en", "beam_size": 2, "vad_filter": False}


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


def test_kokoro_on_the_cpu_never_asks_the_gpu(monkeypatch):
    """spaCy's thinc probes `torch.cuda` when Kokoro imports it, and each probe opens the
    NVIDIA device, waking a suspended card for a voice that runs on the CPU (2026-10-16).
    transformers asks whether a CUDA graph is capturing on every phrase, which starts the
    driver too. The probes must already answer "no GPU" when kokoro is imported."""
    seen = {}

    def probe():
        seen["probed"] = True
        return True

    cuda = SimpleNamespace(
        is_available=probe, device_count=lambda: 1, is_current_stream_capturing=probe
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=cuda, set_num_threads=lambda n: seen.update(threads=n)))

    class Pipeline:
        def __init__(self, lang_code, device):
            seen["at_import"] = (
                cuda.is_available(), cuda.device_count(), cuda.is_current_stream_capturing(), device
            )

        def load_voice(self, voice):
            seen["voice"] = voice

    monkeypatch.setitem(sys.modules, "kokoro", SimpleNamespace(KPipeline=Pipeline))
    from voice.engines import kokoro

    kokoro.load()
    assert seen == {"at_import": (False, 0, False, "cpu"), "voice": "af_heart", "threads": 1}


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


class FakeOnlineStream:
    """Stands in for sherpa_onnx.OnlineStream: keeps the audio and one hypothesis."""

    def __init__(self):
        self.heard = []
        self.rates = []
        self.pending = False
        self.finished = False
        self.result = ""

    def accept_waveform(self, rate, samples):
        self.rates.append(rate)
        self.heard.extend(samples)
        self.pending = True

    def input_finished(self):
        self.finished = True


class FakeOnlineRecognizer:
    """Stands in for sherpa_onnx.OnlineRecognizer: one scripted hypothesis per decode.

    The real one decodes until `is_ready` goes false and leaves the hypothesis in
    the stream, queryable at any point; this pops the script one entry per waveform
    and parks it in the same place.
    """

    def __init__(self, *results):
        self.results = list(results)
        self.streams = []

    def create_stream(self):
        stream = FakeOnlineStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream):
        return stream.pending

    def decode_stream(self, stream):
        stream.pending = False
        if self.results:
            stream.result = self.results.pop(0)

    def get_result(self, stream):
        return stream.result


SPEECH = array("h", [1_000] * 512)


def drive(transcriber, count):
    return [transcriber.accept_frame(SPEECH) for _ in range(count)]


def test_the_sherpa_adapter_is_a_streaming_transcriber():
    adapter = sherpa.SherpaStreamingTranscriber(FakeOnlineRecognizer())
    assert isinstance(adapter, StreamingTranscriber)


def test_the_sherpa_module_imports_with_the_engine_absent():
    """The gate's venv has no sherpa-onnx: a module-level import would hide the suite."""
    assert "sherpa_onnx" not in sys.modules
    assert importlib.reload(sherpa).MODELS
    assert "sherpa_onnx" not in sys.modules


def test_every_model_names_its_three_graphs():
    """A template that forgot `{part}` would download the encoder three times."""
    for repo, names in sherpa.MODELS.values():
        assert "/" in repo
        built = {names.format(part=part) for part in ("encoder", "decoder", "joiner")}
        assert len(built) == 3, names


def test_an_unknown_model_is_refused_by_name(monkeypatch):
    """Before the engine is imported, so a typo is a sentence and not an ImportError."""
    monkeypatch.setenv("PRONIS_VOICE_STREAM_MODEL", "whisper-tiny")
    with pytest.raises(ValueError, match=r"whisper-tiny"):
        sherpa.load()
    assert sherpa.DEFAULT_MODEL in sherpa.MODELS


def test_load_names_the_dependency_group_when_the_engine_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)  # makes `import sherpa_onnx` raise

    with pytest.raises(ImportError, match=r"uv sync --group live"):
        sherpa.load()


def test_growth_is_what_extends_what_was_already_shown():
    assert sherpa.grown("what time", "what time is") == "what time is"
    assert sherpa.grown("", "  what  ") == "what"


def test_a_hypothesis_that_did_not_grow_is_nothing_new():
    assert sherpa.grown("what time", "what time") is None
    assert sherpa.grown("", "") is None
    assert sherpa.grown("", "   ") is None


def test_a_revision_downward_is_suppressed_not_shown():
    """A beam search may revise a hypothesis shorter; the seam promises it never shrinks."""
    assert sherpa.grown("what time is it", "what time") is None
    assert sherpa.grown("what time is it", "when") is None


def test_the_sherpa_adapter_only_ever_reports_growth():
    recognizer = FakeOnlineRecognizer("WHAT", "WHAT TIME", "WHAT", "WHAT TIME IS IT")
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer)

    assert drive(transcriber, 4) == ["WHAT", "WHAT TIME", None, "WHAT TIME IS IT"]


def test_the_sherpa_adapter_keeps_the_longer_text_across_a_shrink():
    recognizer = FakeOnlineRecognizer("WHAT TIME", "WHAT", "WHAT TIME IS IT")
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer)

    drive(transcriber, 3)

    assert transcriber.shown == "WHAT TIME IS IT"


def test_the_sherpa_adapter_hands_over_normalized_floats_at_the_fixed_rate():
    recognizer = FakeOnlineRecognizer()
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer, rate=8_000)

    transcriber.accept_frame(array("h", [32_767, -32_768, 0]))

    stream = recognizer.streams[0]
    assert stream.rates == [8_000]
    assert all(-1.0 <= value <= 1.0 for value in stream.heard)
    assert abs(stream.heard[0] - 1.0) < 1e-4


def test_finish_pads_the_tail_and_closes_the_stream():
    recognizer = FakeOnlineRecognizer("WHAT TIME", "WHAT TIME IS IT")
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer)
    drive(transcriber, 1)
    stream = recognizer.streams[0]
    spoken = len(stream.heard)

    assert transcriber.finish() == "WHAT TIME IS IT"
    assert stream.finished
    assert len(stream.heard) - spoken == int(16_000 * sherpa.TAIL_PADDING_SECONDS)
    assert set(stream.heard[spoken:]) == {0.0}


def test_finish_extends_the_last_partial_even_when_the_tail_shrinks():
    recognizer = FakeOnlineRecognizer("WHAT TIME IS IT", "WHAT")
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer)
    last = drive(transcriber, 1)[0]

    assert transcriber.finish() == last


def test_finish_twice_invents_nothing():
    recognizer = FakeOnlineRecognizer("WHAT TIME", "WHAT TIME IS IT", "AND MORE")
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer)
    drive(transcriber, 1)

    assert transcriber.finish() == transcriber.finish() == "WHAT TIME IS IT"
    assert recognizer.streams[0].heard.count(0.0) == int(16_000 * sherpa.TAIL_PADDING_SECONDS)


def test_finish_after_hearing_nothing_is_none():
    assert sherpa.SherpaStreamingTranscriber(FakeOnlineRecognizer()).finish() is None


def test_reset_starts_a_fresh_stream_and_forgets_the_last_turn():
    recognizer = FakeOnlineRecognizer("WHAT TIME", "WHAT TIME", "HELLO")
    transcriber = sherpa.SherpaStreamingTranscriber(recognizer)
    drive(transcriber, 1)
    transcriber.finish()

    transcriber.reset()

    assert transcriber.shown == ""
    assert drive(transcriber, 1) == ["HELLO"]
    assert len(recognizer.streams) == 2


def test_a_frame_after_finish_is_refused_rather_than_silently_dropped():
    transcriber = sherpa.SherpaStreamingTranscriber(FakeOnlineRecognizer("HI"))
    drive(transcriber, 1)
    transcriber.finish()

    with pytest.raises(RuntimeError, match="reset"):
        transcriber.accept_frame(SPEECH)
