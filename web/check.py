"""Does the browser spotter wake on "hey jarvis" and release after the quiet?

Drives `wake.js` the way a page does, in headless Chrome whose fake microphone
plays a WAV (`--use-file-for-fake-audio-capture`): Kokoro says "Hey Jarvis."
then a request, in four voices, on a quiet-room noise floor; then near-misses.
Each positive must wake once, and release `QUIET_S` seconds after the request's
last word (within `SLACK_S`); the near-misses must never wake. Nothing reaches a
speaker or a real microphone: Chrome is muted and its devices are fakes.

    UV_PROJECT_ENVIRONMENT=.venv-live uv run python web/check.py [--quiet 4]

Exits 1 when fewer than 3 of 4 voices wake, a release is off its time, or any
near-miss wakes.
"""

from __future__ import annotations

import argparse
import http.server
import json
import pathlib
import random
import subprocess
import sys
import tempfile
import threading
import wave

from pronis_voice.audio import SAMPLE_RATE, resample
from pronis_voice.engines import kokoro

HERE = pathlib.Path(__file__).resolve().parent
VOICES = ["af_heart", "am_michael", "bf_emma", "bm_george"]
REQUEST = "What is on my calendar today?"
NEAR_MISS = [
    "Hey Travis, how was the game?",
    "The harvest is late this year.",
    "Jarvis Cocker played in Brussels.",
    "Hey, are you coming to dinner?",
]
LEAD_S = 4.0  # room before the phrase: the model loads while it plays
BEAT_S = 0.6  # the pause after "hey jarvis" the README asks for
TAIL_S = 8.0
SLACK_S = 0.8

PAGE = """<!doctype html><meta charset="utf-8"><script type="module">
import { createWake } from "/wake.js";
const q = new URLSearchParams(location.search);
const log = [];
let t0 = null;
const now = () => (performance.now() - t0) / 1000;
const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
navigator.mediaDevices.getUserMedia = async (c) => {
  const s = await real(c); t0 = performance.now(); return s;
};
const wake = createWake({
  onWake: () => log.push(["wake", now()]),
  onQuiet: () => log.push(["quiet", now()]),
  report: (state, detail) => log.push([state, t0 === null ? 0 : now(), detail || ""]),
});
wake.setQuiet(Number(q.get("quiet")));
wake.arm();
setTimeout(() => {
  wake.disarm();
  fetch("/result", { method: "POST", body: JSON.stringify(log) });
}, Number(q.get("run")) * 1000);
</script>"""


def noise(seconds: float, rng: random.Random) -> list[int]:
    return [rng.randint(-100, 100) for _ in range(int(seconds * SAMPLE_RATE))]


def speak(synthesizer, text: str) -> list[int]:
    pcm: list[int] = []
    for chunk in synthesizer.stream(text):
        pcm += resample(chunk.samples, chunk.rate, SAMPLE_RATE)
    return pcm


def write_wav(path: pathlib.Path, pcm: list[int]) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in pcm))


def chrome() -> str:
    found = sorted(pathlib.Path("~/.cache/ms-playwright").expanduser().glob(
        "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"))
    if not found:
        sys.exit("chrome-headless-shell not found under ~/.cache/ms-playwright")
    return str(found[-1])


def run_page(wav: pathlib.Path, quiet: float, seconds: float) -> list:
    """Serve this directory and the harness, play `wav` as the microphone, return the page's log."""
    result: list = []
    done = threading.Event()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE), **kw)

        def do_GET(self):
            if self.path.startswith("/harness"):
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                super().do_GET()

        def do_POST(self):
            result.extend(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, format, *args):  # noqa: A002 - the base class's name
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as profile:
        browser = subprocess.Popen([
            # --no-sandbox: Chrome's own sandbox needs user namespaces, which AppArmor can deny
            chrome(), "--headless", "--no-sandbox", "--mute-audio", "--no-first-run",
            f"--user-data-dir={profile}", "--enable-logging=stderr", "--v=0",
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}",
            "--autoplay-policy=no-user-gesture-required",
            f"http://127.0.0.1:{server.server_port}/harness?quiet={quiet}&run={seconds}",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            done.wait(seconds + 30)
        finally:
            browser.kill()
            _, err = browser.communicate()
            server.shutdown()
    if not result:  # say why: the page's console lines are in Chrome's log
        lines = [line for line in err.splitlines() if "CONSOLE" in line or "ERROR" in line]
        print("\n".join(lines)[-3000:])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quiet", type=float, default=4.0)
    args = parser.parse_args()
    rng = random.Random(0)
    woke = 0
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for voice in VOICES:
            synthesizer = kokoro.load(voice=voice)
            phrase, request = speak(synthesizer, "Hey Jarvis."), speak(synthesizer, REQUEST)
            pcm = noise(LEAD_S, rng) + phrase + noise(BEAT_S, rng) + request
            spoken_end = len(pcm) / SAMPLE_RATE
            pcm += noise(TAIL_S, rng)
            wav = pathlib.Path(tmp) / f"{voice}.wav"
            write_wav(wav, pcm)
            # stop before the fake microphone loops back to the phrase
            log = run_page(wav, args.quiet, len(pcm) / SAMPLE_RATE - 0.5)
            assert log, f"{voice}: the page reported nothing (did it load?)"
            errors = [e for e in log if e[0] == "error"]
            wakes = [t for name, t, *_ in log if name == "wake"]
            quiets = [t for name, t, *_ in log if name == "quiet"]
            expect = spoken_end + args.quiet
            rounded = [round(t, 1) for t in wakes], [round(t, 1) for t in quiets]
            line = f"{voice:11} wakes {rounded[0]} quiet {rounded[1]}"
            print(f"{line} (release expected {expect:.1f})", flush=True)
            if errors:
                bad.append(f"{voice}: {errors}")
            if len(wakes) == 1:
                woke += 1
                if len(quiets) != 1 or abs(quiets[0] - expect) > SLACK_S:
                    bad.append(f"{voice}: release at {quiets}, expected {expect:.1f}")
            elif wakes:
                bad.append(f"{voice}: woke {len(wakes)} times on one phrase")

        synthesizer = kokoro.load(voice=VOICES[0])
        pcm = noise(LEAD_S, rng)
        for text in NEAR_MISS:
            pcm += speak(synthesizer, text) + noise(1.0, rng)
        wav = pathlib.Path(tmp) / "near-miss.wav"
        write_wav(wav, pcm)
        log = run_page(wav, args.quiet, len(pcm) / SAMPLE_RATE - 0.5)
        assert log, "near-misses: the page reported nothing"
        false = [t for name, t, *_ in log if name == "wake"]
        print(f"near-misses wakes {false}", flush=True)
        if false:
            bad.append(f"near-misses woke at {false}")
        cpu = [e for e in log if e[0] == "armed"]
        print(f"armed after {cpu[0][1]:.1f} s" if cpu else "never armed", flush=True)

    print(f"woke {woke}/{len(VOICES)}")
    if woke < 3:
        bad.append(f"woke only {woke} of {len(VOICES)} voices")
    for line in bad:
        print("FAIL", line)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
