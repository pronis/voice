"""The batch job over a synthetic texting vault.

The real model is a 670 MB review-day download, so what these prove is everything
around it: which embeds get picked up, that a transcribed one is never touched
twice, and that a transcript the decoder did not believe says so in the note.
"""

from __future__ import annotations

import shutil

import pytest

from pronis_voice.interfaces import Transcript
from pronis_voice.transcribe_queue import (
    DEFAULT_MIN_CONFIDENCE,
    QueueReport,
    main,
    run,
    transcript_line,
)

NOTE = """---
source: whatsapp
kind: dm
---

**sam** ·2023-03-04 14:22 ^m8f2a1
![[Attachments/{name}]]

**alex** ·2023-03-04 14:25 ^m8f2b0
Got it.
![[Attachments/IMG-20230304-1425.jpg]]
"""


class ScriptedFileTranscriber:
    """Stands in for the Parakeet adapter: it really opens the file, then answers a script."""

    def __init__(self, *results: Transcript) -> None:
        self.results = list(results)
        self.seen: list[str] = []

    def transcribe_file(self, path: str) -> Transcript:
        with open(path, "rb") as handle:
            handle.read(4)
        self.seen.append(path)
        index = min(len(self.seen) - 1, len(self.results) - 1)
        return self.results[index]


@pytest.fixture
def vault(tmp_path, utterance_wav):
    """A one-note vault whose voice note is the committed fixture WAV."""
    (tmp_path / "Attachments").mkdir()
    shutil.copy(utterance_wav, tmp_path / "Attachments" / "voice-20230304-1422.wav")
    (tmp_path / "sam.md").write_text(NOTE.format(name="voice-20230304-1422.wav"))
    return tmp_path


def note_of(vault):
    return (vault / "sam.md").read_text()


def test_fixture_wav_is_transcribed_under_its_embed(vault):
    transcriber = ScriptedFileTranscriber(Transcript("See you Saturday.", 0.94))

    report = run(vault, transcriber)

    assert report.transcribed == ["voice-20230304-1422.wav"]
    assert report.low_confidence == []
    assert transcriber.seen == [str(vault / "Attachments" / "voice-20230304-1422.wav")]
    lines = note_of(vault).splitlines()
    embed = lines.index("![[Attachments/voice-20230304-1422.wav]]")
    assert lines[embed + 1] == "> *transcript: See you Saturday.*"


def test_image_embeds_are_left_alone(vault):
    run(vault, ScriptedFileTranscriber(Transcript("See you Saturday.", 0.94)))
    lines = note_of(vault).splitlines()
    assert lines[lines.index("![[Attachments/IMG-20230304-1425.jpg]]") + 1 :] == []


def test_existing_marker_skips_the_model(vault):
    run(vault, ScriptedFileTranscriber(Transcript("See you Saturday.", 0.94)))
    before = note_of(vault)

    second = ScriptedFileTranscriber(Transcript("something else entirely", 0.94))
    report = run(vault, second)

    assert second.seen == []
    assert report.skipped == ["voice-20230304-1422.wav"]
    assert note_of(vault) == before


def test_out_of_language_audio_is_flagged_not_asserted(vault):
    """Parakeet v3 covers 25 languages and auto-detects; outside that set it emits
    fluent-looking nonsense at a low mean token probability. The note must carry the
    doubt — the fixture here is the decoder's own answer, which is where it shows up."""
    transcriber = ScriptedFileTranscriber(Transcript("kolla ni to nasu", 0.21))

    report = run(vault, transcriber)

    assert report.low_confidence == ["voice-20230304-1422.wav"]
    line = next(line for line in note_of(vault).splitlines() if line.startswith("> *transcript"))
    assert "low confidence 0.21" in line
    assert "kolla ni to nasu" in line
    # Still a transcript line, so the skip check finds it and the run is resumable.
    assert report.skipped == []
    assert run(vault, transcriber).skipped == ["voice-20230304-1422.wav"]


def test_silence_says_so_rather_than_writing_an_empty_transcript(vault):
    run(vault, ScriptedFileTranscriber(Transcript("", 0.0)))
    assert "(nothing recognised)" in note_of(vault)


def test_missing_attachment_is_reported_and_leaves_no_marker(vault):
    (vault / "Attachments" / "voice-20230304-1422.wav").unlink()
    transcriber = ScriptedFileTranscriber(Transcript("never reached", 0.9))

    report = run(vault, transcriber)

    assert report.missing == ["voice-20230304-1422.wav"]
    assert transcriber.seen == []
    assert "transcript" not in note_of(vault)


def test_traversal_attachment_name_is_rejected_and_leaves_no_marker(vault, tmp_path):
    outside = tmp_path / "Recordings"
    outside.mkdir()
    shutil.copy(vault / "Attachments" / "voice-20230304-1422.wav", outside / "x.wav")
    name = "../Recordings/x.wav"
    (vault / "sam.md").write_text(NOTE.format(name=name))
    transcriber = ScriptedFileTranscriber(Transcript("never reached", 0.9))

    report = run(vault, transcriber)

    assert report.rejected == [name]
    assert transcriber.seen == []
    assert "transcript" not in note_of(vault)


def test_absolute_attachment_name_is_rejected_and_leaves_no_marker(vault, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    target = outside / "private.wav"
    shutil.copy(vault / "Attachments" / "voice-20230304-1422.wav", target)
    name = str(target)
    (vault / "sam.md").write_text(NOTE.format(name=name))
    transcriber = ScriptedFileTranscriber(Transcript("never reached", 0.9))

    report = run(vault, transcriber)

    assert report.rejected == [name]
    assert transcriber.seen == []
    assert "transcript" not in note_of(vault)


def test_one_unreadable_file_does_not_end_the_batch(vault):
    shutil.copy(
        vault / "Attachments" / "voice-20230304-1422.wav",
        vault / "Attachments" / "voice-20230304-1500.m4a",
    )
    (vault / "collaborator.md").write_text(NOTE.format(name="voice-20230304-1500.m4a"))

    class Refusing(ScriptedFileTranscriber):
        def transcribe_file(self, path):
            if path.endswith(".m4a"):
                raise RuntimeError("no decoder for this container")
            return super().transcribe_file(path)

    report = run(vault, Refusing(Transcript("See you Saturday.", 0.94)))

    assert report.transcribed == ["voice-20230304-1422.wav"]
    assert [name for name, _ in report.failed] == ["voice-20230304-1500.m4a"]
    assert "transcript" not in (vault / "collaborator.md").read_text()


def test_one_unreadable_note_does_not_end_the_batch(vault):
    # sorts before "sam.md" so the bad note is hit first and the rest of the walk
    # (and the summary print) must still happen after it raises.
    bad = vault / "adam.md"
    bad.write_bytes(b"\xff\xfe\x00broken")

    report = run(vault, ScriptedFileTranscriber(Transcript("See you Saturday.", 0.94)))

    assert report.transcribed == ["voice-20230304-1422.wav"]
    assert [name for name, _ in report.failed] == ["adam.md"]
    assert report.summary() == (
        "1 transcribed (0 flagged low-confidence), 0 already done, 0 missing, "
        "0 rejected, 1 failed"
    )


def test_dry_run_reports_without_writing(vault):
    before = note_of(vault)
    transcriber = ScriptedFileTranscriber(Transcript("See you Saturday.", 0.94))
    report = run(vault, transcriber, dry_run=True)

    assert report.transcribed == ["voice-20230304-1422.wav"]
    assert note_of(vault) == before
    # a preview must never pay for the model call whose result it discards
    assert transcriber.seen == []


def test_transcript_line_is_one_line_and_confidence_default_is_a_probability():
    assert 0.0 < DEFAULT_MIN_CONFIDENCE < 1.0
    line = transcript_line(Transcript("two\nlines  here", 0.99), DEFAULT_MIN_CONFIDENCE)
    assert line == "> *transcript: two lines here*"


def test_report_summary_counts_every_outcome():
    report = QueueReport(transcribed=["a"], skipped=["b"], low_confidence=["a"], missing=["c"])
    assert report.summary() == (
        "1 transcribed (1 flagged low-confidence), 1 already done, 1 missing, "
        "0 rejected, 0 failed"
    )


def test_an_empty_queue_never_loads_the_model(vault, monkeypatch):
    run(vault, ScriptedFileTranscriber(Transcript("See you Saturday.", 0.94)))
    monkeypatch.setenv("HAI_TEXTING_VAULT", str(vault))

    loads: list[str] = []
    monkeypatch.setattr("pronis_voice.engines.parakeet.load", lambda *a, **k: loads.append("load"))

    assert main([]) == 0
    # every embed already marked, so LazyParakeet must never reach parakeet.load
    assert loads == []
