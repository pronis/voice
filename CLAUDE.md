# hai-voice

The box's speech in and out. The composition's own rules are in `../CLAUDE.md`.

- The box's own voice is the long-lived `--speak` process (JSON lines in, `spoke`/`stopped` out); a barge-in is a `{"stop": true}` line, never a kill, because reloading Kokoro costs seconds.
- A `pacat` write only fills the server's buffer: `drain()` waits the audio out, `stop()` kills the player, and a caller that exits without either cuts its own tail off.
- Kokoro's G2P loads spaCy's `en_core_web_sm` by name, so the live group names it as a wheel URL; `uv sync` here needs `UV_PROJECT_ENVIRONMENT=.venv-live` or it fills the lean `.venv` instead.
- `uv sync` prunes every group it was not given; the engines live in `.venv-live` and are synced with `--group live --group stt` together.
- `hai-addon.toml` makes the always-on wake word the HAI OS addon `voice`: its only contribution is `units/hai-wake.service`. The speech engines stay core (Talk and `hai-whisper.socket` use them), so this repo is cloned on every box; the addon's name and description are copied into hai-os `machine/addons/catalogue.toml` and a test there checks they match.
