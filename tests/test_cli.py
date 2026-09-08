"""The command line's guards.

`--live` is the one mode that opens audio hardware, so nothing here runs it — these
cover the argument handling only, which is worth covering because making the two
file arguments optional for `--live` is exactly the change that could stop them
being required without it.
"""

from __future__ import annotations

import pytest

from hai_voice.__main__ import main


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
