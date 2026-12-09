"""Validation for raw keystroke sessions.

Mirrors site/src/lib/capture/validate.ts. Both are tested against schema/fixtures.

Rules:
- session_id, user_id: non-empty strings, at most 128 characters.
- device: optional object.
- events: non-empty list (at most MAX_EVENTS) of {"type": "down"|"up", "code": non-empty str,
  "key": str, "t": finite number >= 0}, ordered by t (never decreasing).
- Per code, downs and ups alternate, starting with a down and ending with an up.
- Any other fields are allowed and ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

SCHEMA = "stylometry.session.v1"
MAX_EVENTS = 200_000


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_session(s: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(s, dict):
        return ["session must be an object"]
    for f in ("session_id", "user_id"):
        v = s.get(f)
        if not isinstance(v, str) or not v.strip():
            errs.append(f"{f} must be a non-empty string")
        elif len(v) > 128:
            errs.append(f"{f} is longer than 128 characters")
    if "device" in s and not isinstance(s["device"], dict):
        errs.append("device must be an object")
    events = s.get("events")
    if not isinstance(events, list):
        return errs + ["events must be a list"]
    if not events:
        errs.append("events is empty")
    if len(events) > MAX_EVENTS:
        return errs + [f"more than {MAX_EVENTS} events"]

    down: dict[str, bool] = {}
    last_t = -math.inf
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            errs.append(f"events[{i}] must be an object")
            continue
        typ, code, key, t = e.get("type"), e.get("code"), e.get("key"), e.get("t")
        if typ not in ("down", "up"):
            errs.append(f'events[{i}].type must be "down" or "up"')
        if not isinstance(code, str) or not code:
            errs.append(f"events[{i}].code must be a non-empty string")
        if not isinstance(key, str):
            errs.append(f"events[{i}].key must be a string")
        if not _is_num(t) or t < 0:
            errs.append(f"events[{i}].t must be a finite number >= 0")
            continue
        if t < last_t:
            errs.append(f"events[{i}].t goes back in time ({t} < {last_t})")
        last_t = t
        if not isinstance(code, str):
            continue
        is_down = down.get(code, False)
        if typ == "down" and is_down:
            errs.append(f"events[{i}]: {code} pressed again before it was released")
        if typ == "up" and not is_down:
            errs.append(f"events[{i}]: {code} released without being pressed")
        down[code] = typ == "down"
    for code, is_down in down.items():
        if is_down:
            errs.append(f"{code} is never released")
    return errs


@dataclass
class Press:
    code: str
    key: str
    down: float
    up: float
    synthetic: bool = False

    @property
    def hold(self) -> float:
        return self.up - self.down


def presses(events: list[dict]) -> list[Press]:
    """Pair downs with ups, in press order. Assumes a valid session."""
    open_: dict[str, int] = {}
    out: list[Press] = []
    for e in events:
        if e["type"] == "down":
            open_[e["code"]] = len(out)
            out.append(Press(e["code"], e["key"], e["t"], math.nan))
        else:
            i = open_.pop(e["code"], None)
            if i is None:
                continue
            out[i].up = e["t"]
            out[i].synthetic = bool(e.get("synthetic"))
    return out
