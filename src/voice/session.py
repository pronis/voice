"""Turns back to back on one continuous microphone.

Until this existed, `run_turn` was called once per WAV file and returned, which is
why two things that looked finished were not: a partial transcript had nowhere to
be published to, and the words that interrupted a reply had no next turn to be
carried into. Both were waiting on a program that stays alive between turns.

The whole trick is one line — the same iterator is handed to every turn. A fresh
one per turn would reopen the microphone, and whatever was said in the gap would
be lost; worse, it would be lost silently, because a listener that misses the
first half of a sentence still returns a plausible transcript of the second.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence

from .interfaces import StreamingTranscriber
from .pipeline import Turn, VoicePipeline


class Announcing:
    """A `StreamingTranscriber` that reports every partial as it is decoded.

    A partial is only worth anything while it is still being spoken, and `run_turn`
    does not return until the turn is over — so a caller that wants to show one, or
    publish it, has to be told during the turn rather than after it.

    Wrapping the decoder is what makes that need no pipeline change: the seam the
    pipeline already talks to is the exact point every partial passes through, so
    anything that wants them decorates it instead of growing a new parameter.
    """

    def __init__(self, inner: StreamingTranscriber, on_partial: Callable[[str], None]) -> None:
        self.inner = inner
        self.on_partial = on_partial

    def reset(self) -> None:
        self.inner.reset()

    def accept_frame(self, frame: Sequence[int]) -> str | None:
        partial = self.inner.accept_frame(frame)
        if partial is not None:
            self.on_partial(partial)
        return partial

    def finish(self) -> str | None:
        tail = self.inner.finish()
        # The tail is a partial too, and often the only sight of the last words —
        # a caller told about every frame but not this one shows a truncated line.
        if tail is not None:
            self.on_partial(tail)
        return tail


def announce_partials(pipeline: VoicePipeline, on_partial: Callable[[str], None]) -> None:
    """Report this pipeline's partials to `on_partial`. A no-op with no live decoder."""
    if pipeline.streaming_transcriber is not None:
        pipeline.streaming_transcriber = Announcing(pipeline.streaming_transcriber, on_partial)


def run_session(
    pipeline: VoicePipeline,
    source: Iterable[Sequence[int]],
    limit: int | None = None,
) -> Iterator[Turn]:
    """Yield turns until the audio ends, or until `limit` of them have been answered.

    `source` is consumed once, across every turn — see the module docstring. A turn
    that heard no speech means the audio ran out, which for a file is the end and
    for a microphone is a device that died; `Microphone.frames` raises in that case
    rather than returning quietly, so a dead microphone does not read as a silent
    room.

    `limit` exists for the tests and for a bounded run from the command line. Left
    None, this ends only when the audio does.
    """
    stream = iter(source)
    answered = 0
    while limit is None or answered < limit:
        turn = pipeline.run_turn(stream)
        if not turn.heard_speech:
            return
        answered += 1
        yield turn
