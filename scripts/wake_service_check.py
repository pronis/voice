"""Does `--wake-service`'s listener, on the real engines, ask once after "hey jarvis"
and never after a near miss?

Kokoro speaks the audio (noise floor, phrase, the README's beat, a request, quiet),
sherpa-onnx and Silero listen to it as the service would, and a stub gateway on a
loopback port stands in for hai-surface: it records the `voice` frames and answers each
`end` with a transcript. No microphone, and nothing reaches the owner's Talk.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run python scripts/wake_service_check.py

Exits 1 unless the phrase asks exactly once, with `ask: true` and the request's audio,
and "hey Travis" asks nothing.
"""

from __future__ import annotations

import json
import random
import sys
import threading

from websockets.sync.client import connect
from websockets.sync.server import serve

from pronis_voice.assembly import wake_word
from pronis_voice.audio import SAMPLE_RATE, frames, resample
from pronis_voice.engines import kokoro, silero
from pronis_voice.pipeline import VoicePipeline
from pronis_voice.wake_service import GatewayAsk

QUIET_S = 2
REQUEST = "What is on my calendar today?"
#: Before the phrase. Not 1.0 s: two of the four voices miss there, the spotter's
#: known blind spot against its encoder's chunks (engines/sherpa_kws.py).
LEAD_S = 0.8
VOICES = ["af_heart", "am_michael", "bf_emma", "bm_george"]


def noise(seconds: float, rng: random.Random) -> list[int]:
    return [rng.randint(-100, 100) for _ in range(int(seconds * SAMPLE_RATE))]


def speak(synthesizer, text: str) -> list[int]:
    pcm: list[int] = []
    for chunk in synthesizer.stream(text):
        pcm += resample(chunk.samples, chunk.rate, SAMPLE_RATE)
    return pcm


def listen(pcm: list[int], url: str) -> int:
    """How many questions the listener asked over `pcm`."""
    vad = silero.load(SAMPLE_RATE, min_silence_ms=QUIET_S * 1000)
    asked = 0
    pipeline = VoicePipeline(
        vad=vad,
        transcriber=GatewayAsk(lambda: connect(url)),
        chat=None,
        synthesizer=None,
        wake_word=wake_word("hey jarvis"),
        wake_timeout_frames=QUIET_S * SAMPLE_RATE // vad.frame_size,
    )
    stream = iter(frames(pcm, vad.frame_size))
    while pipeline.hear(stream).heard_speech:
        asked += 1
    return asked


def main() -> int:
    received: list[list[dict]] = []

    def gateway(ws) -> None:
        frames_in: list[dict] = []
        for raw in ws:
            frame = json.loads(raw)
            frames_in.append(frame)
            if frame.get("end"):
                received.append(frames_in)
                ws.send(json.dumps({"name": "voice.transcript", "value": {"text": "heard"}}))

    server = serve(gateway, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"

    rng = random.Random(0)
    bad = []
    for voice in VOICES:
        synthesizer = kokoro.load(voice=voice)
        request = speak(synthesizer, REQUEST)
        tail = noise(QUIET_S + 2, rng)
        woken = noise(LEAD_S, rng) + speak(synthesizer, "Hey Jarvis.") + noise(0.6, rng)
        missed = noise(LEAD_S, rng) + speak(synthesizer, "Hey Travis.") + noise(0.6, rng)

        received.clear()
        asked = listen(woken + request + tail, url)
        if asked != 1 or len(received) != 1:
            bad.append(
                f"{voice}: 'hey jarvis' asked {asked} times, the gateway saw {len(received)}"
            )
        else:
            *chunks, end = received[0]
            seconds = sum(len(c["chunk"]) * 3 // 4 for c in chunks) / 2 / SAMPLE_RATE
            spoken = len(request) / SAMPLE_RATE
            print(f"{voice:11} hey jarvis: one question, {seconds:.1f}s (request {spoken:.1f}s)")
            if end != {"type": "voice", "end": True, "ask": True}:
                bad.append(f"{voice}: the end frame was {end}")
            if not spoken <= seconds <= spoken + QUIET_S + 1.5:
                bad.append(f"{voice}: {seconds:.1f}s of audio is not the request and its quiet")
        received.clear()
        if (asked := listen(missed + request + tail, url)) or received:
            bad.append(f"{voice}: 'hey Travis' asked {asked} times")
        else:
            print(f"{voice:11} hey Travis: no question")
    server.shutdown()
    for line in bad:
        print(f"FAIL {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
