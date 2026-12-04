"""The command line's guards, and `--live` with the two devices replaced.

Opening audio hardware is not something a test suite may do on someone's machine,
so the microphone and the speaker are substituted here. That still leaves the part
worth covering: `run_live` is otherwise the one piece of wiring nothing exercises,
and a typo in it would only ever surface in front of a person with a microphone.
"""

from __future__ import annotations

import io
import json
from array import array

import pytest

from pronis_voice.__main__ import main
from pronis_voice.assembly import build_fake_pipeline
from pronis_voice.audio import write_wav
from pronis_voice.engines.whisper import ScriptedStreamingTranscriber, ScriptedTranscriber
from pronis_voice.interfaces import VadEvent

from .conftest import RecordingSynthesizer, ScriptedVAD


def test_the_file_mode_still_demands_both_files():
    for argv in ([], ["in.wav"]):
        with pytest.raises(SystemExit) as exit_code:
            main(argv)
        assert exit_code.value.code == 2


def test_live_refuses_files_rather_than_ignoring_them():
    """Passing a WAV to `--live` means the caller expected it to be read. Silently
    answering the microphone instead would be the wrong kind of helpful."""
    with pytest.raises(SystemExit) as exit_code:
        main(["--live", "in.wav", "out.wav"])

    assert exit_code.value.code == 2


class FakeMicrophone:
    """Twelve frames, then the audio ends — three turns at four frames each."""

    def __init__(self, frame_size, latency_ms=None):
        self.frame_size = frame_size
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def frames(self):
        for index in range(12):
            yield array("h", [index] * self.frame_size)


class FakeSpeaker:
    def __init__(self, latency_ms=None):
        self.played = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def play(self, samples, rate):
        self.played += 1

    def stop(self):
        pass


@pytest.fixture
def live(monkeypatch):
    """`--live` with both devices replaced and no engine loaded."""
    devices = {}

    def fake_build_pipeline(*args, speaker=None, live_transcript=False, **kwargs):
        assert live_transcript, "--live is the mode with somebody watching; partials belong on"
        script = {0: VadEvent.SPEECH_START, 2: VadEvent.SPEECH_END}
        pipeline = build_fake_pipeline(
            ScriptedVAD(script), partials=("what", "what time"), speaker=speaker
        )
        # One frame of reply rather than the fake assembly's tone, so a turn costs a
        # known four frames and the turn boundaries are the test's to decide.
        pipeline.synthesizer = RecordingSynthesizer(chunk_count=1, samples_per_chunk=512)
        return pipeline

    def fake_microphone(frame_size, latency_ms=None):
        devices["microphone"] = FakeMicrophone(frame_size, latency_ms)
        return devices["microphone"]

    def fake_speaker(latency_ms=None):
        devices["speaker"] = FakeSpeaker(latency_ms)
        return devices["speaker"]

    monkeypatch.setattr("pronis_voice.__main__.build_pipeline", fake_build_pipeline)
    monkeypatch.setattr("pronis_voice.__main__.Microphone", fake_microphone)
    monkeypatch.setattr("pronis_voice.__main__.PipeWireSpeaker", fake_speaker)
    return devices


def test_live_answers_turns_and_shows_the_partials(live, capsys):
    assert main(["--live", "--turns", "2"]) == 0

    out, err = capsys.readouterr()
    assert out.count("heard: hello") == 2, "two turns were answered"
    assert "what time" in err, "the growing transcript was shown while the turn ran"


def test_live_plays_every_reply_through_the_speaker(live):
    main(["--live", "--turns", "2"])

    assert live["speaker"].played == 2, "both replies were handed to the device"


def test_live_closes_both_devices_even_though_the_session_ended_itself(live):
    main(["--live", "--turns", "1"])

    assert live["microphone"].closed and live["speaker"].closed


def test_live_reports_failure_when_it_heard_nothing(live, monkeypatch):
    """A session that answered nothing is not a success — a dead microphone and a
    silent room look identical from here, and exit 0 would hide both."""
    monkeypatch.setattr(FakeMicrophone, "frames", lambda self: iter(()))

    assert main(["--live"]) == 1


@pytest.fixture
def scripted_stt(monkeypatch):
    """Install a scripted speech engine on the transcribe-only path.

    The suite must never pull faster-whisper or its 500 MB of weights, and the
    returned stand-in also records whether it was called at all — which is how the
    guards prove they reject a file *before* paying for the model.
    """
    def install(text: str) -> ScriptedTranscriber:
        transcriber = ScriptedTranscriber(text)
        monkeypatch.setattr("pronis_voice.__main__.load_transcriber", lambda: transcriber)
        return transcriber

    return install


def test_transcribe_prints_the_transcript_and_nothing_else(scripted_stt, tmp_path, capsys):
    """The caller is another process reading stdout, so anything else on it is noise."""
    scripted_stt("what time is it")
    wav = tmp_path / "question.wav"
    write_wav(str(wav), array("h", [800] * 1600))

    assert main(["--transcribe", str(wav)]) == 0
    assert capsys.readouterr().out == "what time is it\n"


def test_transcribe_of_silence_is_an_empty_line_not_a_failure(scripted_stt, tmp_path, capsys):
    """A recording nobody spoke into transcribes to nothing, which is an answer."""
    scripted_stt("")
    wav = tmp_path / "silence.wav"
    write_wav(str(wav), array("h", [0] * 1600))

    assert main(["--transcribe", str(wav)]) == 0
    assert capsys.readouterr().out == "\n"


def test_transcribe_reports_a_file_it_cannot_read_without_loading_the_engine(
    scripted_stt, tmp_path, capsys
):
    transcriber = scripted_stt("never spoken")

    for path in (tmp_path / "gone.wav", tmp_path / "notes.txt"):
        if path.suffix == ".txt":
            path.write_text("this is not a RIFF header")
        assert main(["--transcribe", str(path)]) == 1
        err = capsys.readouterr().err
        assert str(path) in err and err.count("\n") == 1, "one line, naming the file"

    assert transcriber.calls == [], "the model is never paid for on a file that cannot be read"


def test_transcribe_refuses_a_rate_it_would_have_to_resample(scripted_stt, tmp_path, capsys):
    """Resampling is not this entry point's job: a wrong rate is the caller's bug,
    and transcribing it anyway would return plausible nonsense."""
    transcriber = scripted_stt("never spoken")
    wav = tmp_path / "slow.wav"
    write_wav(str(wav), array("h", [800] * 800), rate=8_000)

    assert main(["--transcribe", str(wav)]) == 1
    assert "8000 Hz" in capsys.readouterr().err
    assert transcriber.calls == []


def test_transcribe_and_live_are_not_the_same_run(tmp_path):
    """--live opens the microphone; --transcribe reads a file. Guessing between them
    would open audio hardware for a caller that only handed over a recording."""
    with pytest.raises(SystemExit) as exit_code:
        main(["--live", "--transcribe", str(tmp_path / "in.wav")])

    assert exit_code.value.code == 2


class FakeStdin:
    """`sys.stdin` replacement: `read_stdin_blocks` only ever touches `.buffer`."""

    def __init__(self, data: bytes) -> None:
        self.buffer = io.BytesIO(data)


@pytest.fixture
def scripted_stream(monkeypatch):
    """Install a scripted streaming engine, same shape as `scripted_stt` above but
    for `--stream`'s decoder — the suite must never pull sherpa-onnx or its 130 MB
    of weights."""
    def install(*partials: str, tail: str | None = None) -> ScriptedStreamingTranscriber:
        transcriber = ScriptedStreamingTranscriber(*partials, tail=tail)
        monkeypatch.setattr("pronis_voice.__main__.load_streaming_transcriber", lambda: transcriber)
        return transcriber

    return install


def test_stream_refuses_files_and_live_rather_than_guessing(tmp_path):
    """--stream reads a pipe, not a file; combined with --live or a WAV path it is
    an ambiguous invocation, not a request to fall back to one of them."""
    wav = str(tmp_path / "in.wav")
    for argv in (["--stream", wav], ["--stream", wav, "out.wav"], ["--live", "--stream"],
                 ["--transcribe", wav, "--stream"]):
        with pytest.raises(SystemExit) as exit_code:
            main(argv)
        assert exit_code.value.code == 2


def test_stream_prints_ready_then_partials_then_one_final(scripted_stream, monkeypatch, capsys):
    scripted_stream("what", "what time", tail="what time is it")
    pcm = (array("h", [0] * 1024).tobytes()) * 2  # two blocks of silence
    monkeypatch.setattr("pronis_voice.__main__.sys.stdin", FakeStdin(pcm))

    assert main(["--stream"]) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0] == {"ready": True}
    assert lines[-1] == {"final": "what time is it"}
    assert [line["partial"] for line in lines[1:-1]] == ["what", "what time"]


def test_stream_reports_a_missing_engine_on_stderr_and_exits_nonzero(monkeypatch, capsys):
    """The contract's own words: a missing engine exits non-zero with the existing
    ImportError message, not a traceback."""
    def missing():
        raise ImportError("sherpa_onnx is not installed. some install hint")

    monkeypatch.setattr("pronis_voice.__main__.load_streaming_transcriber", missing)

    assert main(["--stream"]) == 1
    assert "sherpa_onnx is not installed" in capsys.readouterr().err
