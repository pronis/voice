"""Regenerate the committed fixture WAVs. Run from the repo root:

    python tests/fixtures/make_fixtures.py

They are deterministic 16 kHz mono PCM16: silence, a voiced-sounding tone burst
(fundamental + two harmonics, amplitude-enveloped), silence. Small enough to
commit, real enough that Silero VAD finds the burst on review day.
"""

from __future__ import annotations

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from pronis_voice.audio import SAMPLE_RATE, write_wav  # noqa: E402

HERE = pathlib.Path(__file__).parent


def burst(seconds: float, fundamental: float = 140.0, gain: float = 0.35) -> list[int]:
    count = int(seconds * SAMPLE_RATE)
    out = []
    for i in range(count):
        t = i / SAMPLE_RATE
        envelope = math.sin(math.pi * i / count) ** 2
        value = (
            math.sin(2 * math.pi * fundamental * t)
            + 0.5 * math.sin(2 * math.pi * 2 * fundamental * t)
            + 0.25 * math.sin(2 * math.pi * 3 * fundamental * t)
        ) / 1.75
        out.append(int(32767 * gain * envelope * value))
    return out


def silence(seconds: float) -> list[int]:
    return [0] * int(seconds * SAMPLE_RATE)


def main() -> None:
    write_wav(str(HERE / "utterance.wav"), silence(0.2) + burst(0.8) + silence(0.4))
    write_wav(
        str(HERE / "barge_in.wav"),
        silence(0.2) + burst(0.6) + silence(0.5) + burst(0.5, fundamental=190.0) + silence(0.2),
    )


if __name__ == "__main__":
    main()
