"""The fixture WAV goes in, a spoken reply comes out — no model, no microphone."""

from pronis_voice.assembly import build_fake_pipeline
from pronis_voice.audio import SAMPLE_RATE, frames, read_wav, write_wav
from pronis_voice.engines.kokoro import ToneSynthesizer
from pronis_voice.engines.whisper import ScriptedTranscriber
from pronis_voice.gateway import EchoChatClient
from pronis_voice.interfaces import VadEvent
from pronis_voice.pipeline import VoicePipeline
from pronis_voice.wake import ScriptedWakeWord

from .conftest import ScriptedVAD

UTTERANCE = {6: VadEvent.SPEECH_START, 30: VadEvent.SPEECH_END}


def test_wav_in_wav_out_round_trip(tmp_path, utterance_wav):
    samples, rate = read_wav(utterance_wav)
    pipeline = build_fake_pipeline(ScriptedVAD(UTTERANCE), transcript="what time is it")

    turn = pipeline.run_turn(frames(samples, 512))

    assert turn.heard_speech and not turn.interrupted
    assert turn.transcript == "what time is it"
    assert turn.reply == "You said: what time is it"
    assert turn.rate == rate
    out = tmp_path / "reply.wav"
    write_wav(str(out), turn.audio, turn.rate)
    written, written_rate = read_wav(str(out))
    assert (written_rate, list(written)) == (turn.rate, list(turn.audio))


def test_only_the_speech_span_reaches_the_transcriber(utterance_wav):
    samples, _ = read_wav(utterance_wav)
    transcriber = ScriptedTranscriber("ok")
    pipeline = VoicePipeline(
        vad=ScriptedVAD(UTTERANCE),
        transcriber=transcriber,
        chat=EchoChatClient(),
        synthesizer=ToneSynthesizer(),
    )

    pipeline.run_turn(frames(samples, 512))

    # frames 6..30 inclusive: start and end frames are both part of the utterance
    assert transcriber.calls == [(30 - 6 + 1) * 512]


def test_silence_produces_no_turn(utterance_wav):
    samples, _ = read_wav(utterance_wav)
    pipeline = build_fake_pipeline(ScriptedVAD({}))

    turn = pipeline.run_turn(frames(samples, 512))

    assert not turn.heard_speech
    assert turn.transcript == "" and not turn.spoke


def test_wake_word_gates_the_turn(utterance_wav):
    samples, _ = read_wav(utterance_wav)
    transcriber = ScriptedTranscriber("ok")
    pipeline = VoicePipeline(
        vad=ScriptedVAD({0: VadEvent.SPEECH_START, 5: VadEvent.SPEECH_END}),
        transcriber=transcriber,
        chat=EchoChatClient(),
        synthesizer=ToneSynthesizer(),
        wake_word=ScriptedWakeWord(fire_after_frames=10),
    )

    turn = pipeline.run_turn(frames(samples, 512))

    # the VAD saw nothing until the wake word fired, so the utterance is the six
    # frames of its own script, not the ten that preceded them
    assert turn.heard_speech
    assert transcriber.calls == [6 * 512]


def test_a_wake_word_that_never_fires_produces_no_turn(utterance_wav):
    samples, _ = read_wav(utterance_wav)
    vad = ScriptedVAD({0: VadEvent.SPEECH_START})
    pipeline = VoicePipeline(
        vad=vad,
        transcriber=ScriptedTranscriber("ok"),
        chat=EchoChatClient(),
        synthesizer=ToneSynthesizer(),
        wake_word=ScriptedWakeWord(fire_after_frames=10_000),
    )

    turn = pipeline.run_turn(frames(samples, 512))

    assert not turn.heard_speech
    assert vad.seen == 0


def test_end_of_input_ends_the_utterance(utterance_wav):
    samples, _ = read_wav(utterance_wav)
    pipeline = build_fake_pipeline(ScriptedVAD({2: VadEvent.SPEECH_START}))

    turn = pipeline.run_turn(frames(samples, 512))

    assert turn.heard_speech
    assert turn.spoke  # the reply is still synthesized, with no input left to interrupt it
    assert turn.rate == SAMPLE_RATE
