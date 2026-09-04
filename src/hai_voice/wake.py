"""Wake word, stubbed behind the interface the real detector will implement.

openWakeWord is the intended engine (custom-trained "hey jarvis"), deferred
because its **pre-trained weights are CC-BY-NC-SA** — non-commercial, share-alike.
Training a wake phrase from scratch avoids that licence; shipping the pre-trained
melspectrogram/embedding models does not. Nothing here depends on it yet.
"""

from __future__ import annotations

from collections.abc import Sequence


class AlwaysAwake:
    """Push-to-talk and open-mic both look like this: the turn is already armed."""

    def reset(self) -> None:
        return None

    def detect(self, frame: Sequence[int]) -> bool:
        return True


class ScriptedWakeWord:
    """Fires after a fixed number of frames — a stand-in with a boundary to test."""

    def __init__(self, fire_after_frames: int = 0) -> None:
        self.fire_after_frames = fire_after_frames
        self._seen = 0

    def reset(self) -> None:
        self._seen = 0

    def detect(self, frame: Sequence[int]) -> bool:
        self._seen += 1
        return self._seen > self.fire_after_frames
