"""Wake words that need no model: the always-armed gate and a test stand-in.

The real detector is `engines/sherpa_kws.py` (sherpa-onnx keyword spotting,
Apache-2.0); openWakeWord was set aside for its CC-BY-NC-SA phrase models (D.3).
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
