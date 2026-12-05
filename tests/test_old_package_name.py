"""`hai_voice` is still importable as an alias of `voice` (rename plan R2, removed in R7)."""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(code: str, *args: str, flags: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *flags, *args, *(["-c", textwrap.dedent(code)] if code else [])],
        capture_output=True, text=True, timeout=60, cwd=ROOT,
    )


def test_old_submodule_is_the_new_object() -> None:
    result = run("""
        import hai_voice.audio as old
        import voice.audio as new
        import voice, hai_voice
        assert old is new and new.__spec__.name == "voice.audio", new.__spec__
        assert hai_voice is voice
        import hai_voice.engines.kokoro as k_old
        import voice.engines.kokoro as k_new
        assert k_old is k_new and k_new.__spec__.name == "voice.engines.kokoro"
    """)
    assert result.returncode == 0, result.stderr


def test_patching_the_old_path_changes_the_new_module() -> None:
    result = run("""
        from unittest import mock
        import voice.audio as new
        with mock.patch("hai_voice.audio.SAMPLE_RATE", 1234):
            assert new.SAMPLE_RATE == 1234
        assert new.SAMPLE_RATE != 1234
    """)
    assert result.returncode == 0, result.stderr


def test_import_warns_about_nothing() -> None:
    result = run("import hai_voice, hai_voice.audio", flags=("-W", "error"))
    assert result.returncode == 0, result.stderr


def test_old_module_flag_exits_like_the_new_one() -> None:
    old = run("", "-m", "hai_voice", "--help")
    new = run("", "-m", "voice", "--help")
    assert new.returncode == 0 and old.returncode == 0, old.stderr
    assert "usage:" in old.stdout
    assert old.stdout.replace("hai_voice", "voice") == new.stdout


def test_plain_name_is_this_repos_package() -> None:
    # Not a namespace package or a same-named folder on sys.path (the composition root has one).
    result = run("""
        import voice
        print(voice.__file__)
    """)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() != "None"
    assert Path(result.stdout.strip()).resolve().parent == (ROOT / "src" / "voice").resolve()
