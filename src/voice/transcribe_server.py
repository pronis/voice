"""`pronis-whisper serve-transcribe`: faster-whisper on the GPU behind one HTTP route.

The OpenAI transcription form (`POST /v1/audio/transcriptions`, multipart) is what
context already sends a lent box, so the door can aim at this worker the same way.
One request at a time: the card is small and a second decode would only fight the
first for it. The worker exits after `PRONIS_WHISPER_IDLE_S` seconds without a request,
which frees the VRAM and lets the NVIDIA card suspend; a socket unit starts it again
on the next connection. `POST /v1/audio/transcriptions/warm` loads the model with no clip, so a
microphone that has just opened pays the start while the person still speaks. Stdlib only,
apart from the engine loaded on the first request.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import sysconfig
import threading
import time
import wave
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .audio import read_wav
from .engines.whisper import FasterWhisperTranscriber

DEFAULT_PORT = 18715
PATH = "/v1/audio/transcriptions"
WARM_PATH = PATH + "/warm"
DEFAULT_MODEL = "large-v3-turbo"
ALLOWED_MODELS = ("large-v3-turbo", "large-v3", "distil-large-v3")
MAX_BODY = 25 * 1024 * 1024
LANGUAGE = re.compile(r"^[a-z]{2,3}$")
# The wheels' lib dirs under site-packages/nvidia: ctranslate2 dlopens them by soname.
CUDA_LIBS = ("cudnn", "cublas", "cuda_runtime")


def cuda_library_path(env_value: str, site_packages: str) -> str | None:
    """The `LD_LIBRARY_PATH` that puts the cuDNN/cuBLAS wheels on the loader path.

    None when there is nothing to add (no wheel dirs, or all already listed): the
    caller re-execs only on a change, so it cannot loop.
    """
    have = [d for d in env_value.split(":") if d]
    add = []
    for name in CUDA_LIBS:
        lib = os.path.join(site_packages, "nvidia", name, "lib")
        if os.path.isdir(lib) and lib not in have:
            add.append(lib)
    return ":".join(add + have) if add else None


def ensure_cuda_libs() -> None:
    """Re-exec once with the wheels' libs on `LD_LIBRARY_PATH`; the loader reads it at start."""
    new = cuda_library_path(os.environ.get("LD_LIBRARY_PATH", ""), sysconfig.get_paths()["purelib"])
    if new:
        os.environ["LD_LIBRARY_PATH"] = new
        # orig_argv, not argv: keeps `pronis-whisper` in the command line of the new image.
        os.execv(sys.executable, sys.orig_argv)


def name_process(comm: str = "/proc/self/comm") -> None:
    """Call this process `pronis-whisper` where context looks (`guests.gpu_users` reads
    `comm`, which is the interpreter's name, not the script's): a worker taken for a foreign
    program on the card makes the door unload the chat model."""
    try:
        with open(comm, "w") as f:
            f.write("pronis-whisper")
    except OSError:
        pass  # not Linux: nothing there reads it


class BadRequest(Exception):
    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.kind = kind


def parse_form(content_type: str, body: bytes) -> dict[str, tuple[bytes, str | None]]:
    """Multipart fields as {name: (bytes, filename)} through the stdlib email parser."""
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body
    )
    if not message.is_multipart():
        raise BadRequest("expected a multipart/form-data body")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            fields[name] = (part.get_payload(decode=True) or b"", part.get_filename())
    return fields


class TranscribeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, load, default_model=DEFAULT_MODEL, idle_s=300.0):
        super().__init__(address, Handler)
        self.load = load  # name -> an object with .language and .transcribe(samples, rate)
        self.default_model = default_model
        self.idle_s = idle_s
        self.lock = threading.Lock()  # one transcription at a time
        self.mutex = threading.Lock()
        self.active = 0
        self.last = time.monotonic()
        self.resident: tuple[str, object] | None = None

    def pick_model(self, requested: str | None) -> str:
        return requested if requested in ALLOWED_MODELS else self.default_model

    def transcriber(self, name: str):
        # Only one resident: a second model would not fit beside the first on a small card.
        if self.resident is None or self.resident[0] != name:
            self.resident = None
            self.resident = (name, self.load(name))
        return self.resident[1]

    def begin(self) -> None:
        with self.mutex:
            self.active += 1

    def end(self) -> None:
        with self.mutex:
            self.active -= 1
            self.last = time.monotonic()

    def watch_idle(self) -> None:
        while True:
            time.sleep(min(1.0, max(self.idle_s / 4, 0.01)))
            with self.mutex:
                if not self.active and time.monotonic() - self.last >= self.idle_s:
                    break
        # Off-thread: shutdown() waits on serve_forever, which runs on the main thread.
        self.shutdown()


class Handler(BaseHTTPRequestHandler):
    server: TranscribeServer

    def log_message(self, format, *args):  # noqa: A002 - signature is the base class's
        print(f"pronis-whisper: {format % args}", file=sys.stderr, flush=True)

    def reply(self, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if status == 413:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def fail(self, status: int, message: str, kind: str) -> None:
        self.reply(status, {"error": {"message": message, "type": kind}})

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"ok": True})
        else:
            self.fail(404, "not found", "not_found_error")

    def do_POST(self):
        if self.path not in (PATH, WARM_PATH):
            return self.fail(404, "not found", "not_found_error")
        self.server.begin()
        try:
            self.reply(200, self.transcribe() if self.path == PATH else self.warm())
        except BadRequest as error:
            self.fail(error.status, str(error), error.kind)
        except Exception as error:  # a model fault must answer, not kill the worker
            self.fail(500, f"{type(error).__name__}: {error}", "server_error")
        finally:
            self.server.end()

    def body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise BadRequest("Content-Length is required") from None
        if length > MAX_BODY:
            raise BadRequest(f"body over {MAX_BODY} bytes", 413, "invalid_request_error")
        return self.rfile.read(length)

    def load(self, name: str):
        """The resident model, the server's lock held by the caller."""
        try:
            return self.server.transcriber(name)
        except Exception as error:  # no CUDA, no wheels, out of memory
            message = f"model {name} did not load: {error}"
            raise BadRequest(message, 503, "unavailable") from error

    def warm(self) -> dict:
        try:
            asked = json.loads(self.body() or b"{}")
        except ValueError:
            raise BadRequest("expected a JSON body") from None
        name = self.server.pick_model(asked.get("model") if isinstance(asked, dict) else None)
        with self.server.lock:
            if self.server.resident is None or self.server.resident[0] != name:
                self.load(name).warm()
        return {"model": name}

    def transcribe(self) -> dict:
        fields = parse_form(self.headers.get("Content-Type", ""), self.body())
        if "file" not in fields or not fields["file"][0]:
            raise BadRequest("a `file` field is required")

        def text(key: str) -> str | None:
            return fields[key][0].decode("utf-8", "replace").strip() if key in fields else None

        language = text("language") or None
        if language is not None and not LANGUAGE.match(language):
            raise BadRequest("`language` must be a 2-3 letter code, e.g. fr")
        if text("response_format") not in (None, "", "json"):
            raise BadRequest("only response_format=json is supported")
        try:
            samples, rate = read_wav(io.BytesIO(fields["file"][0]))
        except (wave.Error, EOFError, ValueError) as error:
            raise BadRequest(f"not a 16-bit WAV: {error}") from None
        name = self.server.pick_model(text("model"))
        with self.server.lock:
            engine = self.load(name)
            engine.language = language
            return {"text": engine.transcribe(samples, rate)}


def load_gpu(name: str) -> FasterWhisperTranscriber:
    from faster_whisper import WhisperModel

    options = {"device": "cuda", "compute_type": "int8_float16"}
    try:
        # Asking the hub whether the weights changed costs up to a second of every start.
        model = WhisperModel(name, local_files_only=True, **options)
    except FileNotFoundError:  # not downloaded yet (huggingface_hub's LocalEntryNotFoundError)
        model = WhisperModel(name, **options)
    return FasterWhisperTranscriber(model, beam_size=5, vad_filter=True)


def serve(port: int, load, default_model: str, idle_s: float) -> int:
    server = TranscribeServer(("127.0.0.1", port), load, default_model, idle_s)
    threading.Thread(target=server.watch_idle, daemon=True).start()
    print(f"pronis-whisper: 127.0.0.1:{port}, idle exit {idle_s:g}s", file=sys.stderr, flush=True)
    server.serve_forever()
    server.server_close()
    print("pronis-whisper: idle, exiting", file=sys.stderr, flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["serve-transcribe"]:
        print("usage: pronis-whisper serve-transcribe", file=sys.stderr)
        return 2
    ensure_cuda_libs()
    name_process()
    default = os.environ.get("PRONIS_WHISPER_MODEL", DEFAULT_MODEL)
    return serve(
        int(os.environ.get("PRONIS_WHISPER_PORT", DEFAULT_PORT)),
        load_gpu,
        default if default in ALLOWED_MODELS else DEFAULT_MODEL,
        float(os.environ.get("PRONIS_WHISPER_IDLE_S", 300)),
    )
