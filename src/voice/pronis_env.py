"""A copy of `env()` from the engine's `openjarvis/core/pronis.py`.

This package cannot import openjarvis. Keep it identical to that function until the old names go
(plan `docs/plans/2026-12-04-pronis-rename.md`, F7).
"""

from __future__ import annotations

import os


def env(name: str, default: str | None = None) -> str | None:
    """`PRONIS_X` if set, else `HAI_X`, else `default`.

    `name` is the old `HAI_X`; `PRONIS_X` is also accepted. A variable set to ""
    counts as set, as with `os.environ.get`.
    """
    prefix = "PRONIS_" if name.startswith("PRONIS_") else "HAI_"
    suffix = name.removeprefix(prefix)
    for key in (f"PRONIS_{suffix}", f"HAI_{suffix}"):
        if key in os.environ:
            return os.environ[key]
    return default
