"""The always-on wake word's service, against stand-ins: no model, no microphone, no
socket. What it owes surface is the frames it sends; what it owes the owner is that
his setting turns it on and off."""

import base64
import json
import os
from array import array

import pytest

from voice.engines.sherpa_kws import DEFAULT_PHRASE
from voice.wake_service import CHUNK, GatewayAsk, quiet_seconds, until_changed, wake_phrase


def test_the_quiet_seconds_are_the_owners_wake_setting(tmp_path):
    settings = tmp_path / "model.json"
    assert quiet_seconds(settings) == 0, "never set is off"
    settings.write_text(json.dumps({"model": "local", "wake": "4"}))
    assert quiet_seconds(settings) == 4
    settings.write_text(json.dumps({"wake": ""}))
    assert quiet_seconds(settings) == 0


def test_the_phrase_is_the_owners_setting_or_hey_jarvis(tmp_path):
    settings = tmp_path / "model.json"
    assert wake_phrase(settings) == DEFAULT_PHRASE == "hey jarvis", "never set"
    settings.write_text(json.dumps({"wake": "4", "wake_phrase": "ok computer"}))
    assert wake_phrase(settings) == "ok computer"
    for unset in ("", "   ", None, 3):
        settings.write_text(json.dumps({"wake_phrase": unset}))
        assert wake_phrase(settings) == DEFAULT_PHRASE, unset


def test_a_corrupt_settings_file_is_loud_not_off(tmp_path):
    settings = tmp_path / "model.json"
    settings.write_text("{not json")
    with pytest.raises(ValueError):
        quiet_seconds(settings)
    with pytest.raises(ValueError):
        wake_phrase(settings)


def test_the_frames_stop_when_the_owner_changes_the_setting(tmp_path):
    settings = tmp_path / "model.json"
    settings.write_text(json.dumps({"wake": "4"}))

    def frames():
        for index in range(100):
            if index == 30:
                settings.write_text(json.dumps({"wake": "0"}))
                os.utime(settings, ns=(1, 1))
            yield [index]

    seen = [frame[0] for frame in until_changed(frames(), settings, every=10)]

    assert seen == list(range(30)), "the change is noticed at the next look, frame 30's"


class FakeSocket:
    """The sync websockets client's surface: `send`, `recv(timeout=)`, a context."""

    def __init__(self, *answers: dict) -> None:
        self.sent: list[dict] = []
        self.closed = False
        self.answers = [json.dumps(answer) for answer in answers]

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def recv(self, timeout: float | None = None) -> str:
        return self.answers.pop(0)


def test_an_utterance_goes_out_as_chunks_then_one_end_that_asks():
    greeting = {"type": "STATE_SNAPSHOT"}
    transcript = {"type": "CUSTOM", "name": "voice.transcript", "value": {"text": "what time"}}
    socket = FakeSocket(greeting, transcript)
    samples = list(range(CHUNK + 10))

    text = GatewayAsk(lambda: socket).transcribe(samples, 16_000)

    assert text == "what time"
    *chunks, end = socket.sent
    assert end == {"type": "voice", "end": True, "ask": True}
    assert len(chunks) == 2 and all(c["type"] == "voice" and c["rate"] == 16_000 for c in chunks)
    pcm = b"".join(base64.b64decode(c["chunk"]) for c in chunks)
    assert list(array("h", pcm)) == samples


def test_a_refused_question_is_nothing_heard():
    socket = FakeSocket({"type": "CUSTOM", "name": "refused", "value": {"type": "chat"}})

    assert GatewayAsk(lambda: socket).transcribe([0] * 10, 16_000) == ""


def test_a_wake_opens_the_question_at_once_and_streams_what_is_heard():
    """Pages show listening from the first frame the gateway gets: sent at the phrase,
    not once the owner has finished speaking."""
    transcript = {"type": "CUSTOM", "name": "voice.transcript", "value": {"text": "what time"}}
    socket = FakeSocket(transcript)
    ask = GatewayAsk(lambda: socket)

    ask.woke(True)
    assert socket.sent == [{"type": "voice", "rate": 16_000, "chunk": "", "wake": True}]
    ask.accept_frame([1, 2])
    ask.accept_frame([3])
    assert ask.transcribe([9] * 100, 16_000) == "what time"

    *chunks, end = socket.sent
    assert end == {"type": "voice", "end": True, "ask": True}
    pcm = b"".join(base64.b64decode(c["chunk"]) for c in chunks)
    assert list(array("h", pcm)) == [1, 2, 3], "the streamed frames, not the batch again"
    assert socket.closed


def test_a_wake_nobody_spoke_after_closes_without_asking():
    socket = FakeSocket()
    ask = GatewayAsk(lambda: socket)

    ask.woke(True)
    ask.woke(False)

    assert socket.closed
    assert not [m for m in socket.sent if m.get("end")]


class Restarted(Exception):
    """`os.execv` never returns; raising is how a stand-in ends the loop there."""


def _serve_through(monkeypatch, tmp_path, picks):
    """Run `serve` with stand-ins, the owner's setting taking each of `picks` in turn;
    the command it restarted itself with, or None when it was still polling at the end."""
    import contextlib
    import sys

    from voice import assembly, devices, wake_service
    from voice.engines import silero

    settings = tmp_path / "pronis" / "surface" / "model.json"
    settings.parent.mkdir(parents=True)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    left = iter(picks)

    class Polled(Exception):
        pass

    def choose(*_):
        try:
            settings.write_text(json.dumps({"wake": next(left)}))
        except StopIteration:
            raise Polled from None

    class Pipeline:
        def __init__(self, **_):
            pass

        def hear(self, frames):
            choose()
            return type("Turn", (), {"heard_speech": False})()

    class Mic(contextlib.nullcontext):
        def __init__(self, *_, **__):
            super().__init__(self)

        def frames(self):
            return iter(())

    def execv(path, argv):
        raise Restarted(path, argv)

    monkeypatch.setitem(sys.modules, "websockets", type(sys)("websockets"))
    for name, member in (("exceptions", "WebSocketException"), ("sync.client", "connect")):
        module = type(sys)(f"websockets.{name}")
        setattr(module, member, type(member, (Exception,), {}))
        monkeypatch.setitem(sys.modules, f"websockets.{name}", module)
    monkeypatch.setattr(wake_service, "cockpit_token", lambda: "t")
    monkeypatch.setattr(wake_service.time, "sleep", choose)
    monkeypatch.setattr(wake_service.os, "execv", execv)
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "voice", "--wake-service"])
    monkeypatch.setattr(assembly, "wake_word", lambda *_: object())
    monkeypatch.setattr(silero, "load", lambda *_, **__: type("Vad", (), {"frame_size": 512})())
    monkeypatch.setattr(devices, "list_sources", lambda *_: [])
    monkeypatch.setattr(devices, "pick_source", lambda *_: "mic")
    monkeypatch.setattr(devices, "CleanedSource", contextlib.nullcontext)
    monkeypatch.setattr(devices, "Microphone", Mic)
    monkeypatch.setattr("voice.pipeline.VoicePipeline", Pipeline)
    choose()
    try:
        wake_service.serve(None, 0.1)
    except Restarted as restarted:
        return restarted.args
    except Polled:
        return None


def test_switched_off_it_restarts_itself_to_give_the_models_memory_back(monkeypatch, tmp_path):
    import sys

    assert _serve_through(monkeypatch, tmp_path, ["2", ""]) == (
        sys.executable, [sys.executable, "-m", "voice", "--wake-service"]
    )


def test_off_from_the_start_it_only_waits(monkeypatch, tmp_path):
    assert _serve_through(monkeypatch, tmp_path, ["", "", ""]) is None, "nothing loaded to free"


def test_another_setting_changed_while_on_keeps_the_models(monkeypatch, tmp_path):
    assert _serve_through(monkeypatch, tmp_path, ["2", "4", "2"]) is None
