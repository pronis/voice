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

Since 2026-09-08 it also drives the two streaming candidates from
docs/STREAMING-OPTIONS.md (sherpa-onnx and Vosk) to produce the latency numbers
that document said it could not verify. Those two are measured, never graded:
FLOOR is a regression bar for the engines this repo ships, and lowering it so a
candidate passes would delete the only thing it means.

`RTFx` is audio duration over decode time, so 10.0 means ten seconds of speech
decoded per second of CPU and anything above 1.0 keeps up with a speaker. The
decode clock wraps the whole call, file read included, so all four are comparable;
`first-partial` is measured from the first frame fed, because a live pipeline hands
the recogniser decoded frames rather than a path.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run --group live --no-sync \
        python scripts/live_asr_check.py
"""

from __future__ import annotations

import functools
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

PARAKEET = "nemo-parakeet-tdt-0.6b-v3"
WHISPER = "distil-small.en"
# Two sizes of the same streaming architecture -- see scripts/fetch_models.py for
# why both, and the run output for the answer.
SHERPA = {
    # What hai-voice ships behind `StreamingTranscriber` since 2026-09-11, and
    # the model it replaced, kept so the run says what the swap bought. The 20M
    # Zipformer is gone: it returned an empty string for two of these three
    # sentences, which docs/STREAMING-OPTIONS.md records and nothing needs to
    # re-download 40 MB to be told again.
    "sherpa-70M": (
        "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "{part}-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
    ),
    "nemotron-0.6b": (
        "csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25",
        "{part}.int8.onnx",
    ),
}
VOSK = "vosk-model-small-en-us-0.15"

# Frames a live pipeline would hand a streaming recogniser, not a tuning knob:
# 100 ms is the order `VoicePipeline._listen` already works in.
FRAME_SECONDS = 0.1
RATE = 16000

# Silence around the sentence, fed to the streaming engines only. Not a thumb on
# the scale: a mic stream is already running when speech starts and keeps running
# after it, so a cache-based streaming encoder always has this. espeak's file
# begins on the first phoneme instead, and measured 2026-09-08 the 70M Zipformer
# loses its opening words without it ("BROWN FOX STUMP SOBER THE LAZY NOG" ->
# "THE WIG BROWN FOX JUMP SOBER THE LAZY DOG"). The batch engines get the file
# unpadded because they are handed a complete utterance by construction.
LEAD_SECONDS = 0.5
TAIL_SECONDS = 0.5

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

# Below this, something is wrong with the engine rather than with the voice. It
# applies to the two batch engines this repo ships and to nothing else.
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


def load_16k(path: pathlib.Path):
    """Mono float32 at 16 kHz, which is what both streaming models were trained on.

    espeak-ng writes 22050 Hz and neither sherpa-onnx nor Vosk resamples for you.
    faster-whisper's own audio loader is already a dependency and already does
    exactly this resample, so nothing new is added for it.
    """
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=RATE)


def stream_frames(samples):
    """The padded utterance, in the frame size a live pipeline would deliver."""
    import numpy as np

    def silence(seconds: float):
        return np.zeros(int(RATE * seconds), dtype=np.float32)

    samples = np.concatenate([silence(LEAD_SECONDS), samples, silence(TAIL_SECONDS)])
    step = int(RATE * FRAME_SECONDS)
    for start in range(0, len(samples), step):
        yield samples[start : start + step]


def sherpa_engine(repo: str, names: str):
    import sherpa_onnx
    from huggingface_hub import hf_hub_download

    # Per file, not snapshot_download: fetch_models.py pulls only the four int8
    # graphs, and a filtered snapshot fails snapshot_download's completeness check.
    # local_files_only, because this check times decodes -- a silent download
    # inside a timed call would be reported as latency.
    def local(name: str) -> str:
        return hf_hub_download(repo, name, local_files_only=True)

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=local("tokens.txt"),
        encoder=local(names.format(part="encoder")),
        decoder=local(names.format(part="decoder")),
        joiner=local(names.format(part="joiner")),
        num_threads=2,
        provider="cpu",
    )

    def transcribe(path: pathlib.Path) -> str:
        samples = load_16k(path)
        stream = recognizer.create_stream()
        transcribe.first_partial = None
        start = time.perf_counter()
        for frame in stream_frames(samples):
            stream.accept_waveform(RATE, frame)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            if transcribe.first_partial is None and recognizer.get_result(stream).strip():
                transcribe.first_partial = time.perf_counter() - start
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return recognizer.get_result(stream).strip()

    return transcribe


def vosk_engine():
    import json

    import numpy as np
    from vosk import KaldiRecognizer, Model, SetLogLevel

    SetLogLevel(-1)  # the loader prints a dozen Kaldi LOG lines otherwise
    model = Model(model_name=VOSK)

    def transcribe(path: pathlib.Path) -> str:
        samples = load_16k(path)
        recognizer = KaldiRecognizer(model, RATE)
        transcribe.first_partial = None
        start = time.perf_counter()
        said = []
        for frame in stream_frames(samples):
            pcm = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            if recognizer.AcceptWaveform(pcm):
                said.append(json.loads(recognizer.Result())["text"])
            elif transcribe.first_partial is None:
                if json.loads(recognizer.PartialResult())["partial"].strip():
                    transcribe.first_partial = time.perf_counter() - start
        said.append(json.loads(recognizer.FinalResult())["text"])
        return " ".join(part for part in said if part).strip()

    return transcribe


def run(label: str, build, tmp: pathlib.Path, graded: bool = True) -> tuple[str, float]:
    """Transcribe every sentence, timing each one.

    `graded` is what FLOOR applies to. The two batch engines are the ones this
    repo actually ships behind `Transcriber`, so a bad score there is a
    regression. sherpa-onnx and Vosk are candidates being measured for
    docs/STREAMING-OPTIONS.md, not engines in use — their overlap is a number to
    read, and moving FLOOR so they clear it would delete the only thing it means.
    """
    try:
        transcribe = build()
    except Exception as error:  # a missing weight is an absence, not a failure
        print(f"  {label}: ABSENT — {type(error).__name__}: {error}")
        return "absent", 0.0

    scores, rtfs, decodes, partials = [], [], [], []
    for i, sentence in enumerate(SENTENCES):
        wav = tmp / f"{label}-{i}.wav"
        render(sentence, wav)
        seconds = wav_seconds(wav)
        started = time.perf_counter()
        heard = transcribe(wav)
        decode = time.perf_counter() - started
        rtf = seconds / decode if decode else float("inf")
        score = overlap(sentence, heard)
        scores.append(score)
        rtfs.append(rtf)
        decodes.append(decode)
        first = getattr(transcribe, "first_partial", None)
        if first is not None:
            partials.append(first)
        shown = f" first-partial {first * 1000:.0f}ms" if first is not None else ""
        print(
            f"  {label} {score:.2f}  audio {seconds:.2f}s  decode {decode:.3f}s"
            f"  RTFx {rtf:.1f}{shown}  heard: {heard!r}"
        )

    worst = min(scores)
    timing = (
        f"decode {sum(decodes) / len(decodes):.3f}s mean,"
        f" RTFx {sum(rtfs) / len(rtfs):.1f} mean ({min(rtfs):.1f} worst)"
    )
    if partials:
        timing += f", first partial {sum(partials) / len(partials) * 1000:.0f}ms mean"
    else:
        timing += ", no incremental results exposed by this API"
    if not graded:
        print(f"  {label}: measured (not graded) — worst overlap {worst:.2f}; {timing}")
        return "measured", worst
    verdict = "ok" if worst >= FLOOR else "FAILED"
    print(f"  {label}: {verdict} — worst {worst:.2f} of {len(scores)}, floor {FLOOR}; {timing}")
    return verdict, worst


def wav_seconds(path: pathlib.Path) -> float:
    import wave

    with wave.open(str(path)) as f:
        return f.getnframes() / f.getframerate()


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
        for label, (repo, names) in SHERPA.items():
            build = functools.partial(sherpa_engine, repo, names)
            results[label] = run(label, build, tmp, graded=False)
        results["vosk"] = run("vosk", vosk_engine, tmp, graded=False)

    failed = [name for name, (verdict, _) in results.items() if verdict == "FAILED"]
    absent = [name for name, (verdict, _) in results.items() if verdict == "absent"]
    if failed:
        print(f"LIVE ASR FAILED: {' '.join(failed)}")
        return 1
    print(f"LIVE ASR OK{' (absent: ' + ' '.join(absent) + ')' if absent else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
