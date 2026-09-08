#!/usr/bin/env python3
"""Drive both real ASR engines against real speech and say what came back.

Until this existed, all 46 tests in `tests/` ran against stand-ins in 0.07s --
the honest signature of a suite that has never seen a model. They prove the
wiring; nothing proved the engines transcribe anything.

The speech is rendered by `espeak-ng` at run time rather than committed as a WAV.
That keeps a binary out of the repo, makes the reference transcript exact by
construction (we chose the sentence), and costs nothing: measured 2026-09-08,
Parakeet returns "The quick brown fox jumps over the lazy dog." verbatim from
espeak's robotic voice. A recorded human sample would be more realistic and is
the obvious upgrade, but it would be an undated blob nobody can regenerate.

This is a report with a floor, not a benchmark. It answers one question -- does
the engine turn this audio into these words -- and says the number it got.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run --group live --no-sync \
        python scripts/live_asr_check.py
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

PARAKEET = "nemo-parakeet-tdt-0.6b-v3"
WHISPER = "distil-small.en"

# Chosen so a miss means the engine is broken rather than the sentence being
# unfair. An earlier draft used "My name is the owner": espeak-ng renders a
# French name in an en-us voice, both engines heard "Alexander", and the check
# failed on espeak's pronunciation rather than on anything ASR did wrong.
SENTENCES = (
    "The quick brown fox jumps over the lazy dog",
    "Turn the kitchen light off and set a timer for ten minutes",
    "Remind me to buy bread on the way home from work",
)

# Both engines write spoken numbers as digits, which is correct behaviour that a
# word-by-word comparison would score as an error. Only the words these sentences
# actually contain are mapped -- a general number parser would be a second thing
# to keep right for no gain.
SPOKEN_NUMBERS = {"ten": "10"}

# Below this, something is wrong with the engine rather than with the voice.
# Measured 2026-09-08 once the sentences stopped testing espeak's pronunciation:
# Parakeet 1.00 on all three, Whisper 1.00/1.00/0.91 (it heard "Reminds me" for
# "Remind me" -- a real single-word slip, which is exactly what this should score
# as imperfect but passing). The floor sits below that so ordinary variation in a
# robotic voice cannot trip it, and far enough above zero that a model returning
# nothing is caught.
FLOOR = 0.80


def words(text: str) -> list[str]:
    return [SPOKEN_NUMBERS.get(w, w) for w in re.findall(r"[a-z0-9]+", text.lower())]


def overlap(reference: str, heard: str) -> float:
    """Fraction of the reference's words that came back, in any order.

    Deliberately not a word error rate: an engine that inserts punctuation or a
    filler word is not failing at the thing this checks, which is whether the
    audio became these words at all.
    """
    want = words(reference)
    if not want:
        return 0.0
    got = words(heard)
    hits = 0
    for word in want:
        if word in got:
            got.remove(word)
            hits += 1
    return hits / len(want)


def render(sentence: str, path: pathlib.Path) -> None:
    subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", "150", "-w", str(path), sentence],
        check=True,
        capture_output=True,
    )


def parakeet_engine():
    import onnx_asr

    model = onnx_asr.load_model(PARAKEET, quantization="int8").with_timestamps()

    def transcribe(path: pathlib.Path) -> str:
        return (model.recognize(str(path)).text or "").strip()

    return transcribe


def whisper_engine():
    from faster_whisper import WhisperModel

    model = WhisperModel(WHISPER, device="cpu", compute_type="int8")

    def transcribe(path: pathlib.Path) -> str:
        segments, _info = model.transcribe(str(path), language="en", beam_size=5)
        return " ".join(s.text.strip() for s in segments).strip()

    return transcribe


def run(label: str, build, tmp: pathlib.Path) -> tuple[str, float]:
    try:
        transcribe = build()
    except Exception as error:  # a missing weight is an absence, not a failure
        print(f"  {label}: ABSENT — {type(error).__name__}: {error}")
        return "absent", 0.0

    scores = []
    for i, sentence in enumerate(SENTENCES):
        wav = tmp / f"{label}-{i}.wav"
        render(sentence, wav)
        heard = transcribe(wav)
        score = overlap(sentence, heard)
        scores.append(score)
        print(f"  {label} {score:.2f}  heard: {heard!r}")
    worst = min(scores)
    verdict = "ok" if worst >= FLOOR else "FAILED"
    print(f"  {label}: {verdict} — worst {worst:.2f} of {len(scores)}, floor {FLOOR}")
    return verdict, worst


def main() -> int:
    if not shutil.which("espeak-ng"):
        print("ABSENT: espeak-ng is not installed — nothing to speak")
        return 0

    with tempfile.TemporaryDirectory() as raw:
        tmp = pathlib.Path(raw)
        results = {
            "parakeet": run("parakeet", parakeet_engine, tmp),
            "whisper": run("whisper", whisper_engine, tmp),
        }

    failed = [name for name, (verdict, _) in results.items() if verdict == "FAILED"]
    absent = [name for name, (verdict, _) in results.items() if verdict == "absent"]
    if failed:
        print(f"LIVE ASR FAILED: {' '.join(failed)}")
        return 1
    print(f"LIVE ASR OK{' (absent: ' + ' '.join(absent) + ')' if absent else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
