"""Batch voice-note transcription over a texting vault — the background half of the sidecar.

V1 answers one live turn; this walks a texting-vault (hai-texting `FORMAT.md`) and
fills in the `voice transcript` row of its field mapping: a `> *transcript: …*` line
written directly under the message's `![[Attachments/…]]` embed. That line is also
the resume marker — an embed that already carries one is never transcribed again, so
the job can be killed at any point and restarted, which is what makes it safe as an
idle-triggered background job.

Privacy: built and tested on synthetic fixtures only. The first run over real voice
notes is the owner's, by hand, from the runbook in `README.md`.
"""

from __future__ import annotations

import argparse
import pathlib
import re
from dataclasses import dataclass, field

from .interfaces import FileTranscriber, Transcript
from .pronis_env import env

ATTACHMENTS_DIR = "Attachments"
AUDIO_SUFFIXES = frozenset({".wav", ".opus", ".ogg", ".oga", ".m4a", ".aac", ".mp3", ".flac"})

# `![[Attachments/voice-note.opus]]`, with Obsidian's optional `|display` part.
EMBED = re.compile(r"!\[\[" + ATTACHMENTS_DIR + r"/([^\]|]+?)\s*(?:\|[^\]]*)?\]\]")
MARKER = "> *transcript"

# Parakeet reports its own log-probabilities; below this mean per-token probability
# the transcript is written flagged rather than as fact. A starting point to be
# calibrated on the owner's first real run, not a measured constant.
DEFAULT_MIN_CONFIDENCE = 0.65


@dataclass
class QueueReport:
    transcribed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    low_confidence: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{len(self.transcribed)} transcribed "
            f"({len(self.low_confidence)} flagged low-confidence), "
            f"{len(self.skipped)} already done, {len(self.missing)} missing, "
            f"{len(self.rejected)} rejected, {len(self.failed)} failed"
        )


def is_audio(name: str) -> bool:
    return pathlib.Path(name).suffix.lower() in AUDIO_SUFFIXES


def transcript_line(transcript: Transcript, min_confidence: float, indent: str = "") -> str:
    """One line, never more: a transcript that broke the note's shape would not
    survive hai-texting's re-import."""
    text = " ".join(transcript.text.split()) or "(nothing recognised)"
    if transcript.confidence < min_confidence:
        return (
            f"{indent}{MARKER} (low confidence {transcript.confidence:.2f}, "
            f"may be mistranscribed): {text}*"
        )
    return f"{indent}{MARKER}: {text}*"


def notes(vault: pathlib.Path):
    """Every conversation note, in a stable order; `Attachments/` holds media, not notes."""
    attachments = vault / ATTACHMENTS_DIR
    return sorted(p for p in vault.rglob("*.md") if attachments not in p.parents)


def transcribe_note(
    note: pathlib.Path,
    vault: pathlib.Path,
    transcriber: FileTranscriber,
    report: QueueReport,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    dry_run: bool = False,
) -> bool:
    """Fill in every un-transcribed audio embed in one note. True when the note changed.

    dry_run counts the embeds that would be sent to the model without loading it or
    opening the audio — the report's transcribed/low_confidence split isn't available
    since no transcript was ever produced.
    """
    lines = note.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    changed = False

    for index, line in enumerate(lines):
        out.append(line)
        match = EMBED.search(line)
        if match is None or not is_audio(match.group(1)):
            continue

        name = match.group(1)
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if following.lstrip().startswith(MARKER):
            report.skipped.append(name)
            continue

        attachments = (vault / ATTACHMENTS_DIR).resolve()
        audio = (vault / ATTACHMENTS_DIR / name).resolve()
        if not audio.is_relative_to(attachments):
            # `name` comes from hai-texting message bodies, which are third-party text:
            # a `..` traversal or an absolute path must not escape Attachments/.
            report.rejected.append(name)
            continue
        if not audio.is_file():
            report.missing.append(name)
            continue

        if dry_run:
            # a preview must never pay for the model call whose result it discards
            report.transcribed.append(name)
            continue

        try:
            transcript = transcriber.transcribe_file(str(audio))
        except Exception as error:  # one unreadable container must not end the batch
            report.failed.append((name, f"{type(error).__name__}: {error}"))
            continue

        report.transcribed.append(name)
        if transcript.confidence < min_confidence:
            report.low_confidence.append(name)
        indent = line[: len(line) - len(line.lstrip())]
        out.append(transcript_line(transcript, min_confidence, indent))
        changed = True

    if changed:
        note.write_text("\n".join(out) + "\n", encoding="utf-8")
    return changed


def run(
    vault: pathlib.Path,
    transcriber: FileTranscriber,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    dry_run: bool = False,
) -> QueueReport:
    report = QueueReport()
    for note in notes(vault):
        try:
            transcribe_note(note, vault, transcriber, report, min_confidence, dry_run)
        except (OSError, UnicodeDecodeError) as error:  # one unreadable note must not end the batch
            report.failed.append((note.name, f"{type(error).__name__}: {error}"))
    return report


class LazyParakeet:
    """Loads the model on the first file that actually needs it.

    An idle-triggered job wakes far more often than the queue has work; paying 670 MB
    of weights to discover an empty queue is the difference between a background job
    and a nuisance.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name
        self.inner: FileTranscriber | None = None

    def transcribe_file(self, path: str) -> Transcript:
        if self.inner is None:
            from .engines import parakeet

            self.inner = parakeet.load(self.model_name or parakeet.DEFAULT_MODEL)
        return self.inner.transcribe_file(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hai-voice-transcribe-queue", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--vault",
        default=env("HAI_TEXTING_VAULT"),
        help="texting-vault root (default: $HAI_TEXTING_VAULT)",
    )
    parser.add_argument("--model", default=None, help="onnx-asr model name")
    parser.add_argument(
        "--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE,
        help="below this mean per-token probability a transcript is written flagged",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report what would be written, change nothing"
    )
    args = parser.parse_args(argv)

    if not args.vault:
        parser.error("no vault: pass --vault or set HAI_TEXTING_VAULT")
    vault = pathlib.Path(args.vault).expanduser()
    if not vault.is_dir():
        parser.error(f"{vault}: not a directory")

    report = run(vault, LazyParakeet(args.model), args.min_confidence, args.dry_run)
    print(f"{'would write: ' if args.dry_run else ''}{report.summary()}")
    for name in report.rejected:
        print(f"rejected (escapes {ATTACHMENTS_DIR}/): {name}")
    for name, reason in report.failed:
        print(f"failed: {name}: {reason}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
