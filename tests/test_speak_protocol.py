"""`--speak`'s protocol logic, driven by the tone synthesizer — no TTS, no speaker.

`speak_lines` is the part worth testing directly: argparse wiring lives in
`test_cli.py`, and the thread that reads stdin and kills the speaker cannot be
tested without audio hardware. This is the exact shape hai-surface's gateway
codes its caller against.
"""

from __future__ import annotations

from pronis_voice.__main__ import speak_lines
from pronis_voice.engines.kokoro import ToneSynthesizer


class FakeSpeaker:
    """What a speaker does, remembered instead of heard."""

    def __init__(self) -> None:
        self.chunks: list[int] = []
        self.drains = 0
        self.stops = 0

    def play(self, samples, rate) -> None:
        self.chunks.append(len(samples))

    def drain(self) -> None:
        self.drains += 1

    def stop(self) -> None:
        self.stops += 1
        self.chunks.clear()


def test_ready_is_the_first_event_and_the_only_one():
    speaker = FakeSpeaker()
    events = list(speak_lines(ToneSynthesizer(), speaker, [{"text": "hello there"}]))

    assert events[0] == {"ready": True}
    assert events.count({"ready": True}) == 1


def test_a_line_is_spoken_and_reported_once_it_has_been_heard():
    speaker = FakeSpeaker()
    events = list(speak_lines(ToneSynthesizer(), speaker, [{"text": "hello there"}]))

    assert events[-1] == {"spoke": "hello there"}
    # The tone synthesizer is one chunk per word, so this is the whole sentence.
    assert len(speaker.chunks) == 2
    # Drained, not left in the buffer: without it the tail of the reply is cut
    # off by whatever the caller does next.
    assert speaker.drains == 1


def test_nothing_is_said_for_an_empty_line_or_a_bare_stop():
    speaker = FakeSpeaker()
    events = list(
        speak_lines(ToneSynthesizer(), speaker, [{"text": "   "}, {"stop": True}, {}])
    )

    assert events == [{"ready": True}]
    assert speaker.chunks == []
    assert speaker.drains == 0


def test_a_cut_reply_stops_mid_sentence_and_says_so():
    """Barge-in: `stopped()` is another thread's news in the real thing, and the
    reply must not keep going to the end of the sentence after it turns true."""
    speaker = FakeSpeaker()
    events = list(
        speak_lines(ToneSynthesizer(), speaker, [{"text": "one two three four"}],
                    stopped=lambda: True)
    )

    assert events[-1] == {"stopped": "one two three four"}
    assert speaker.chunks == []
    # A cut reply is never drained — draining is waiting for audio to finish, and
    # what was buffered has already been dropped.
    assert speaker.drains == 0


def test_the_reply_after_a_cut_one_is_spoken_normally():
    """The stop applies to the utterance it interrupted, not to the process: the
    gateway's next reply has to be heard."""
    speaker = FakeSpeaker()
    cut = [True]
    lines = [{"text": "interrupted one"}, {"text": "the next one"}]

    def stopped() -> bool:
        return cut[0]

    def scripted():
        for line in lines:
            yield line
            cut[0] = False

    events = list(speak_lines(ToneSynthesizer(), speaker, scripted(), stopped))

    assert events[1] == {"stopped": "interrupted one"}
    assert events[2] == {"spoke": "the next one"}
    assert speaker.drains == 1


def test_a_stop_that_lands_mid_chunk_still_kills_the_player():
    """The stop arrives after the check that would have caught it, while the
    chunk is being handed over. `play` opens a new player for anything it is
    given, so the cut has to be re-applied after the write or the reply carries
    on for one more phrase."""
    speaker = FakeSpeaker()

    def stopped() -> bool:
        # False until the first chunk has been handed over, true from then on —
        # which is exactly the window the pre-check cannot see.
        return len(speaker.chunks) > 0

    events = list(speak_lines(ToneSynthesizer(), speaker, [{"text": "one two three"}], stopped))

    assert events[-1] == {"stopped": "one two three"}
    assert speaker.stops == 1
    assert speaker.drains == 0


def test_a_line_with_the_next_already_waiting_is_not_drained():
    """The caller sends one sentence ahead: draining between them would leave a
    gap the length of the next sentence's synthesis. Only the last one drains."""
    speaker = FakeSpeaker()
    lines = [{"text": "first one"}, {"text": "second one"}]
    waiting = iter([True, False])

    events = list(speak_lines(ToneSynthesizer(), speaker, lines, more=lambda: next(waiting)))

    assert events[1:] == [{"spoke": "first one"}, {"spoke": "second one"}]
    assert len(speaker.chunks) == 4
    assert speaker.drains == 1


def test_a_stop_cuts_the_lines_queued_behind_the_one_playing(monkeypatch, capsys):
    """`run_speak` with its synthesizer and speaker replaced: the caller has sent
    a line ahead, so a stop must cut it too, and a line after the stop is new."""
    import io
    import json
    import threading

    from pronis_voice.__main__ import main

    stopped = threading.Event()

    class BlockingSynthesizer(ToneSynthesizer):
        def stream(self, text):
            # The first line plays until the stop arrives: the barge-in mid-sentence.
            if text == "first one":
                stopped.wait(5)
            yield from super().stream(text)

    class StoppingSpeaker(FakeSpeaker):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def stop(self):
            super().stop()
            stopped.set()

    lines = [{"text": "first one"}, {"text": "sent ahead"}, {"stop": True}, {"text": "after it"}]
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(json.dumps(m) + "\n" for m in lines)))
    entry = "pronis_voice.__main__"
    monkeypatch.setattr(f"{entry}.load_synthesizer", lambda voice: BlockingSynthesizer())
    monkeypatch.setattr(f"{entry}.PipeWireSpeaker", lambda latency_ms: StoppingSpeaker())
    # run_speak installs SIGTERM/SIGINT handlers; pytest keeps its own.
    monkeypatch.setattr("signal.signal", lambda *args: None)

    assert main(["--speak"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events == [{"ready": True}, {"stopped": "first one"}, {"stopped": "sent ahead"},
                      {"spoke": "after it"}]
