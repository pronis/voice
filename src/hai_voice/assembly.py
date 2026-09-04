"""One call that wires the real engines, and one that wires stand-ins.

Nothing else in the package imports torch, faster-whisper or kokoro, so the
tests, the gate and `--help` all run on a machine that has none of them.
"""

from __future__ import annotations

from .audio import SAMPLE_RATE
from .engines import kokoro, silero, whisper
from .engines.kokoro import ToneSynthesizer
from .engines.whisper import ScriptedTranscriber
from .gateway import DEFAULT_BASE_URL, EchoChatClient, GatewayChatClient
from .pipeline import VoicePipeline
from .wake import AlwaysAwake


def build_pipeline(
    base_url: str = DEFAULT_BASE_URL,
    model: str = "local",
    stt_model: str = whisper.DEFAULT_MODEL,
    voice: str = kokoro.DEFAULT_VOICE,
    system_prompt: str | None = None,
) -> VoicePipeline:
    """The Blueprint slot 10 default: Silero VAD, faster-whisper, gateway, Kokoro."""
    return VoicePipeline(
        vad=silero.load(SAMPLE_RATE),
        transcriber=whisper.load(stt_model),
        chat=GatewayChatClient(base_url, model=model, system_prompt=system_prompt),
        synthesizer=kokoro.load(voice=voice),
        wake_word=AlwaysAwake(),
    )


def build_fake_pipeline(vad, transcript: str = "hello", reply_template: str = "You said: {text}"):
    """The same assembly with every engine scripted — what the tests drive."""
    return VoicePipeline(
        vad=vad,
        transcriber=ScriptedTranscriber(transcript),
        chat=EchoChatClient(reply_template),
        synthesizer=ToneSynthesizer(),
        wake_word=AlwaysAwake(),
    )
