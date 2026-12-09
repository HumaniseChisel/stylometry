# capture

Pure-Python helpers for the raw keystroke session format (`stylometry.session.v1`, see `docs/capture.md`).
No third-party dependencies.

- `capture.validate_session(obj) -> list[str]`: problems with a session; empty means valid.
- `capture.presses(events)`: pair downs with ups.
- `capture.legacy.legacy_to_session(...)`: convert a v1 `{"name", "keystrokeLogs"}` sample.
- `capture.legacy.session_to_legacy_logs(...)`: the reverse, only for the old demo model.
- `python -m capture.convert_v1 IN_DIR OUT_DIR`: convert the committed v1 samples.

Tests: `cd backend/capture && python -m pytest`.
