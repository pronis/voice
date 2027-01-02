"""The GPU worker's HTTP face, driven over a real socket with a stand-in model."""

from __future__ import annotations

import http.client
import json
import threading
import time
import uuid

import pytest

from voice import transcribe_server
from voice.audio import wav_bytes
from voice.transcribe_server import (
    DEFAULT_MODEL,
    TranscribeServer,
    cuda_library_path,
)


class FakeModel:
    def __init__(self, name):
        self.name = name
        self.language = "unset"
        self.warmed = 0

    def warm(self):
        self.warmed += 1

    def transcribe(self, samples, rate):
        return f"{self.name}|{self.language}|{len(samples)}|{rate}"


@pytest.fixture
def worker():
    loaded = []

    def load(name):
        loaded.append(name)
        return FakeModel(name)

    servers = []

    def start(idle_s=300.0):
        server = TranscribeServer(("127.0.0.1", 0), load, DEFAULT_MODEL, idle_s)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    start.loaded = loaded
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def post(server, fields, path="/v1/audio/transcriptions", raw=None):
    boundary = uuid.uuid4().hex
    body = b""
    for name, value in fields.items():
        extra = '; filename="a.wav"' if name == "file" else ""
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"{extra}\r\n\r\n'
        body += head.encode()
        body += (value if isinstance(value, bytes) else str(value).encode()) + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    conn.request(
        "POST", path, raw if raw is not None else body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    response = conn.getresponse()
    return response.status, json.loads(response.read())


WAV = wav_bytes([1, 2, 3, 4])


def test_health(worker):
    server = worker()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
    conn.request("GET", "/health")
    response = conn.getresponse()
    assert (response.status, json.loads(response.read())) == (200, {"ok": True})


def test_a_transcription_goes_through_the_model(worker):
    server = worker()
    status, body = post(server, {"file": WAV, "language": "fr", "response_format": "json"})
    assert (status, body) == (200, {"text": f"{DEFAULT_MODEL}|fr|4|16000"})


def test_warming_loads_and_runs_the_model_once_before_any_clip(worker):
    server = worker()
    warm = "/v1/audio/transcriptions/warm"
    for _ in range(2):
        status, _body = post(server, {}, path=warm, raw=b'{"model": "large-v3"}')
        assert status == 200
    assert worker.loaded == ["large-v3"] and server.resident[1].warmed == 1
    status, body = post(server, {"file": WAV, "model": "large-v3"})
    assert status == 200 and body["text"].startswith("large-v3|")
    assert worker.loaded == ["large-v3"]  # the clip found it loaded
    assert post(server, {}, path=warm, raw=b"{")[0] == 400


def test_a_bad_language_is_a_400(worker):
    server = worker()
    assert post(server, {"file": WAV, "language": "english"})[0] == 400  # too long, lowercase
    status, body = post(server, {"file": WAV, "language": "FR"})
    assert status == 400 and body["error"]["type"] == "invalid_request_error"
    assert "language" in body["error"]["message"]


def test_a_non_json_format_and_a_non_wav_are_400(worker):
    server = worker()
    assert post(server, {"file": WAV, "response_format": "srt"})[0] == 400
    assert post(server, {"file": b"not a wav"})[0] == 400
    assert post(server, {"language": "fr"})[0] == 400


def test_an_oversized_body_is_a_413(worker):
    server = worker()
    # Headers only: the worker answers before reading, so a real 25 MB body would hit a closed pipe.
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    conn.putrequest("POST", "/v1/audio/transcriptions")
    conn.putheader("Content-Type", "multipart/form-data; boundary=x")
    conn.putheader("Content-Length", str(25 * 1024 * 1024 + 1))
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 413 and "message" in json.loads(response.read())["error"]


def test_a_model_name_outside_the_allowed_set_falls_back_and_one_is_resident(worker):
    server = worker()
    assert post(server, {"file": WAV, "model": "Qwen/Qwen3-ASR-1.7B"})[1]["text"].startswith(
        f"{DEFAULT_MODEL}|"
    )
    assert post(server, {"file": WAV, "model": "large-v3"})[1]["text"].startswith("large-v3|")
    assert server.resident[0] == "large-v3"
    post(server, {"file": WAV, "model": "large-v3"})
    assert worker.loaded == [DEFAULT_MODEL, "large-v3"]  # cached per name, no reload


def test_a_model_that_will_not_load_is_a_503(worker):
    server = worker()
    server.load = lambda name: (_ for _ in ()).throw(RuntimeError("no CUDA"))
    status, body = post(server, {"file": WAV})
    assert status == 503 and "no CUDA" in body["error"]["message"]


def test_a_crash_in_the_model_is_a_500(worker):
    server = worker()

    class Broken(FakeModel):
        def transcribe(self, samples, rate):
            raise ValueError("boom")

    server.load = Broken
    assert post(server, {"file": WAV})[0] == 500


def test_the_worker_exits_after_the_idle_time(worker):
    server = worker(idle_s=0.2)
    watcher = threading.Thread(target=server.watch_idle, daemon=True)
    watcher.start()
    watcher.join(5)
    assert not watcher.is_alive()
    time.sleep(0.2)
    with pytest.raises(OSError):  # shutdown() stopped serve_forever; the fixture closes the socket
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=1)
        conn.request("GET", "/health")
        conn.getresponse()


def test_a_request_in_flight_defers_the_idle_exit(worker):
    server = worker(idle_s=0.2)
    server.begin()
    t = threading.Thread(target=server.watch_idle, daemon=True)
    t.start()
    time.sleep(0.6)
    assert t.is_alive()
    server.end()
    t.join(3)
    assert not t.is_alive()


def test_the_loader_path_gains_the_wheel_dirs_once(tmp_path):
    for name in ("cudnn", "cublas"):
        (tmp_path / "nvidia" / name / "lib").mkdir(parents=True)
    cudnn, cublas = (str(tmp_path / "nvidia" / n / "lib") for n in ("cudnn", "cublas"))
    assert cuda_library_path("/x", str(tmp_path)) == f"{cudnn}:{cublas}:/x"
    assert cuda_library_path("", str(tmp_path)) == f"{cudnn}:{cublas}"
    assert cuda_library_path(f"{cudnn}:{cublas}:/x", str(tmp_path)) is None  # no re-exec loop
    assert cuda_library_path("/x", str(tmp_path / "nowhere")) is None


def test_the_worker_names_itself_where_the_door_looks(tmp_path):
    comm = tmp_path / "comm"
    comm.write_text("python3\n")
    transcribe_server.name_process(str(comm))
    assert comm.read_text() == "pronis-whisper"
