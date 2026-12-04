"""Does the wake word fire on its phrase and stay quiet on near-misses?

Kokoro speaks every sentence below in four voices; each recording, on a noise
floor, goes through the real sherpa-onnx keyword spotter frame by frame, the way
the microphone feeds it. Each wake sentence is started at 30 lead-in offsets,
because recall depends on where the phrase falls against the encoder's chunks;
each near-miss at 5. Prints one line per recording, then recall, false wakes and
the spotter's CPU cost as a real-time factor. Exits 1 on any false wake or a
recall under 80%. Synthetic speech is the easy case: this proves the engine and
the phrase, while the threshold for a real room comes from the microphone.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run python scripts/live_wake_check.py \
        [--phrase "hey jarvis"] [--threshold 0.1]
"""

from __future__ import annotations

import argparse
import random
import time

from pronis_voice.audio import SAMPLE_RATE, frames, resample
from pronis_voice.engines import kokoro, sherpa_kws

POSITIVE = [
    "Hey Jarvis, what's on my calendar today?",
    "Hey Jarvis.",
    "Okay, hey Jarvis, turn the music down.",
]
NEAR_MISS = [
    "Hey Travis, how was the game?",
    "The harvest is late this year.",
    "Hey, are you coming to dinner?",
    "He gave the service a bad review.",
    "Jarvis Cocker played in Brussels.",
    "Have this, it's yours.",
]
VOICES = ["af_heart", "am_michael", "bf_emma", "bm_george"]
#: 0.5 to 1.6 s of room before the phrase, in steps that do not divide a chunk.
OFFSETS = [int(SAMPLE_RATE * (0.5 + 0.037 * step)) for step in range(30)]
RECALL_FLOOR = 0.8


def noise(samples: int, rng: random.Random) -> list[int]:
    """A quiet room (about -50 dBFS) rather than digital silence, which no mic gives."""
    return [rng.randint(-100, 100) for _ in range(samples)]


def speak(synthesizer, text: str) -> list[int]:
    pcm: list[int] = []
    for chunk in synthesizer.stream(text):
        pcm += resample(chunk.samples, chunk.rate, SAMPLE_RATE)
    return pcm


def fired(wake, pcm: list[int]) -> bool:
    wake.reset()
    return any([wake.detect(frame) for frame in frames(pcm, 512)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phrase", default=sherpa_kws.DEFAULT_PHRASE)
    parser.add_argument("--threshold", type=float, default=sherpa_kws.DEFAULT_THRESHOLD)
    args = parser.parse_args()

    wake = sherpa_kws.load(args.phrase, threshold=args.threshold)
    rng = random.Random(0)
    hits = positives = false_wakes = negatives = 0
    audio_seconds = spent = 0.0
    for voice in VOICES:
        synthesizer = kokoro.load(voice=voice)
        for text in POSITIVE + NEAR_MISS:
            pcm = speak(synthesizer, text)
            wanted = text in POSITIVE
            offsets = OFFSETS if wanted else OFFSETS[::6]
            fires = 0
            for lead in offsets:
                clip = noise(lead, rng) + pcm + noise(SAMPLE_RATE, rng)
                start = time.perf_counter()
                fires += fired(wake, clip)
                spent += time.perf_counter() - start
                audio_seconds += len(clip) / SAMPLE_RATE
            if wanted:
                hits, positives = hits + fires, positives + len(offsets)
            else:
                false_wakes, negatives = false_wakes + fires, negatives + len(offsets)
            mark = "FALSE" if fires and not wanted else "wake" if wanted else "ok"
            print(f"{mark:5} fired {fires:2}/{len(offsets):2}  {voice:11} {text}")

    recall = hits / positives
    print(
        f"phrase={args.phrase!r} threshold={args.threshold}  "
        f"recall {hits}/{positives} ({recall:.0%})  false wakes {false_wakes}/{negatives}  "
        f"real-time factor {spent / audio_seconds:.3f} (one thread)"
    )
    return 0 if recall >= RECALL_FLOOR and false_wakes == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
