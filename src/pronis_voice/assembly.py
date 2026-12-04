"""One call that wires the real engines, and one that wires stand-ins.

Nothing else in the package imports torch, faster-whisper or kokoro, so the
tests, the gate and `--help` all run on a machine that has none of them.
"""

from __future__ import annotations

from collections.abc import Sequence

from .audio import SAMPLE_RATE
from .engines import kokoro, sherpa_kws, sherpa_onnx, silero, whisper
from .engines.kokoro import ToneSynthesizer
from .engines.whisper import ScriptedStreamingTranscriber, ScriptedTranscriber
from .gateway import DEFAULT_BASE_URL, EchoChatClient, GatewayChatClient
from .interfaces import Speaker
from .pipeline import VoicePipeline
from .wake import AlwaysAwake


def build_pipeline(
    base_url: str = DEFAULT_BASE_URL,
    model: str = "local",
    stt_model: str = whisper.DEFAULT_MODEL,
    voice: str = kokoro.DEFAULT_VOICE,
    system_prompt: str | None = None,
    live_transcript: bool = False,
    speaker: Speaker | None = None,
    wake_phrase: str | None = None,
) -> VoicePipeline:
    """The Blueprint slot 10 default: Silero VAD, faster-whisper, gateway, Kokoro.

    `live_transcript` adds the second, streaming decoder that fills
    `turn.partial_transcript` while someone is still speaking and `turn.interruption`
    when they talk over an answer. It is off by default because it is a second engine
    and a second model download, and because the batch transcriber alone is what a
    turn is answered from either way — see docs/LIVE-TRANSCRIPT.md for what it does
    and does not give you.

    `speaker` is where the reply is heard. Without one the reply is only collected
    into `turn.audio`, which is all a file-in/file-out run needs — but barge-in then
    has nothing anyone could actually interrupt, so a live session passes one.

    `wake_phrase` arms the sherpa-onnx keyword spotter; without one every voice is
    answered, a television included.
    """
    return VoicePipeline(
        vad=silero.load(SAMPLE_RATE),
        transcriber=whisper.load(stt_model),
        chat=GatewayChatClient(base_url, model=model, system_prompt=system_prompt),
        synthesizer=kokoro.load(voice=voice),
        wake_word=wake_word(wake_phrase),
        streaming_transcriber=sherpa_onnx.load(SAMPLE_RATE) if live_transcript else None,
        speaker=speaker,
    )


def wake_word(phrase: str | None, threshold: float = sherpa_kws.DEFAULT_THRESHOLD):
    return sherpa_kws.load(phrase, threshold=threshold) if phrase else AlwaysAwake()


def build_listener(
    phrase: str = sherpa_kws.DEFAULT_PHRASE,
    threshold: float = sherpa_kws.DEFAULT_THRESHOLD,
    stt_model: str = whisper.DEFAULT_MODEL,
) -> VoicePipeline:
    """Wake word, VAD and batch transcriber only: what `--dictate` runs `hear` on.

    No chat client and no synthesizer, so no gateway has to answer and Kokoro is
    never loaded.
    """
    return VoicePipeline(
        vad=silero.load(SAMPLE_RATE),
        transcriber=whisper.load(stt_model),
        chat=None,
        synthesizer=None,
        wake_word=wake_word(phrase, threshold),
    )


def build_fake_pipeline(
    vad,
    transcript: str = "hello",
    reply_template: str = "You said: {text}",
    partials: Sequence[str] = (),
    tail: str | None = None,
    speaker: Speaker | None = None,
):
    """The same assembly with every engine scripted — what the tests drive.

    `partials` scripts the live decoder, one per frame; `tail` is the ending only
    `finish()` reveals. Left empty, no streaming transcriber is wired at all, which
    is the same shape `build_pipeline` has by default.
    """
    return VoicePipeline(
        vad=vad,
        transcriber=ScriptedTranscriber(transcript),
        chat=EchoChatClient(reply_template),
        synthesizer=ToneSynthesizer(),
        wake_word=AlwaysAwake(),
        streaming_transcriber=(
            ScriptedStreamingTranscriber(*partials, tail=tail) if partials else None
        ),
        speaker=speaker,
    )
