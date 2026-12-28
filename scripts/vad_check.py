"""Does the speech detector without PyTorch hear exactly what the `silero-vad` package hears?

`engines/silero.py` runs the package's ONNX model with its own small wrapper, so that a
listener left on all day never loads torch. Silero does not say its two model files agree,
so this plays recordings through both, each one as it is, at a tenth of its volume and
under noise, and compares every window's score and every start and end.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run python scripts/vad_check.py [WAV ...]

With no WAV it plays the ones in `tests/fixtures/`. A recording of your own microphone,
16-bit mono, is the better test. Exits 1 on a different event, on a score more than 0.001
apart, on recordings without speech, or when our detector loaded torch. Run it after a
`silero-vad` or `onnxruntime` upgrade.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from voice.audio import SAMPLE_RATE, frames, read_wav, resample, to_float
from voice.engines import silero
from voice.interfaces import VadEvent

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
APART = 0.001


def played(samples, rng: random.Random):
    """The recording in three conditions, each with quiet after it so that the speech ends."""
    quiet = [0] * SAMPLE_RATE
    samples = [*samples, *quiet]
    yield "as it is", samples
    yield "quiet", [s // 10 for s in samples]
    yield "noisy", [max(-32768, min(32767, s + rng.randint(-800, 800))) for s in samples]


def main(paths: list[str]) -> int:
    ours = silero.load()
    if "torch" in sys.modules:
        print("FAIL our detector loaded torch")
        return 1
    import torch
    from silero_vad import VADIterator, load_silero_vad

    model = load_silero_vad()
    theirs = VADIterator(model, threshold=0.5, sampling_rate=SAMPLE_RATE)
    rng = random.Random(0)
    windows = speech = starts = 0
    worst, bad = 0.0, []
    for path in paths or sorted(str(p) for p in FIXTURES.glob("*.wav")):
        samples, rate = read_wav(path)
        if rate != SAMPLE_RATE:
            samples = resample(samples, rate, SAMPLE_RATE)
        for condition, pcm in played(samples, rng):
            where = f"{Path(path).name} ({condition})"
            cut = list(frames(pcm, ours.frame_size))
            tensors = [torch.tensor(to_float(f), dtype=torch.float32) for f in cut]
            ours.reset()
            model.reset_states()
            for frame, tensor in zip(cut, tensors, strict=True):
                score = ours.model(to_float(frame))
                worst = max(worst, abs(score - model(tensor, SAMPLE_RATE).item()))
                windows, speech = windows + 1, speech + (score >= 0.5)
            ours.reset()
            theirs.reset_states()
            heard = [ours.process(frame) for frame in cut]
            expected = [
                VadEvent.SPEECH_START if "start" in (e or {}) else
                VadEvent.SPEECH_END if e else None
                for e in map(theirs, tensors)
            ]
            starts += heard.count(VadEvent.SPEECH_START)
            if heard != expected:
                bad.append(f"{where}: the starts and ends differ")
    print(f"{windows} windows, {speech} of speech, {starts} starts, worst score gap {worst:.6f}")
    if not starts:
        bad.append("no speech in any recording: nothing was compared")
    if worst > APART:
        bad.append(f"a score is {worst:.4f} apart")
    for line in bad:
        print(f"FAIL {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
