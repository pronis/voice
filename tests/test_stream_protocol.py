"""`--stream`'s protocol logic, driven by a scripted decoder — no engine, no stdin.

`stream_lines` is the only part of `--stream` worth testing directly: argparse
wiring and the stdin read loop are exercised in `test_cli.py`, but this is the
exact shape another agent is coding its caller against.
"""

from __future__ import annotations

from pronis_voice.__main__ import stream_lines
from pronis_voice.engines.whisper import ScriptedStreamingTranscriber

SCRIPT = ("what", "what time", "what time", "what time is it")
TAIL = "what time is it in Brussels"
FRAME = [0] * 1024


def test_ready_is_the_first_event_and_the_only_one():
    events = list(stream_lines(ScriptedStreamingTranscriber(*SCRIPT), [FRAME] * len(SCRIPT)))

    assert events[0] == {"ready": True}
    assert events.count({"ready": True}) == 1


def test_partials_are_only_emitted_when_the_hypothesis_grows():
    """SCRIPT repeats "what time" once — the frame the decoder heard nothing new
    in must not become a line on stdout."""
    events = list(stream_lines(ScriptedStreamingTranscriber(*SCRIPT), [FRAME] * len(SCRIPT)))

    partials = [event["partial"] for event in events if "partial" in event]
    assert partials == ["what", "what time", "what time is it"]


def test_exactly_one_final_and_it_is_the_last_event():
    events = list(
        stream_lines(ScriptedStreamingTranscriber(*SCRIPT, tail=TAIL), [FRAME] * len(SCRIPT))
    )

    finals = [event for event in events if "final" in event]
    assert len(finals) == 1
    assert events[-1] == finals[0]
    assert finals[0]["final"] == TAIL


def test_final_is_present_even_when_no_partial_ever_grew():
    """A recording with no speech in it: the decoder never returns a partial, and
    the caller still gets exactly one `final` line at EOF — the empty string, same
    convention `--transcribe` uses for a silent recording."""
    events = list(stream_lines(ScriptedStreamingTranscriber(), [FRAME] * 3))

    assert events == [{"ready": True}, {"final": ""}]


def test_ready_lands_before_the_first_block_is_read():
    """A caller pulling `stream_lines` one event at a time gets `ready` without
    touching `blocks` — this is what lets it print `ready` before it would block
    on the first read of a live pipe."""
    pulled = []

    def blocks():
        pulled.append(True)
        yield FRAME

    generator = stream_lines(ScriptedStreamingTranscriber("hi"), blocks())

    assert next(generator) == {"ready": True}
    assert pulled == [], "the block generator must not have been touched yet"
