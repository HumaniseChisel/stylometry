"""Validation for raw keystroke sessions (spec 1, docs/specs/event-schema.md).

Mirrors site/src/lib/capture/validate.ts. Both are tested against tests/fixtures/sessions
and cross-checked with docs/specs/event-schema.json.

Spec rules: no top-level fields beyond schema_version (=1), session_id, user_id, source,
device ("desktop"|"mobile"|"unknown"), prompt (str|null), meta (object), events; events is a
list of at least 2 {"type": "down"|"up", "code": str, "key"?: str|null, "t": number,
"repeat"?: bool} with no other fields, ordered by t.

strict_pairing (default True) adds what the site guarantees: code never empty, t >= 0,
per code downs and ups alternate starting with a down, every key is released, and
meta.synthetic_up only names "up" events. Converted public datasets may not meet these;
validate them with strict_pairing=False.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = 1
MAX_EVENTS = 200_000
TOP_KEYS = {"schema_version", "session_id", "user_id", "source", "device", "prompt", "meta", "events"}
EVENT_KEYS = {"type", "code", "key", "t", "repeat"}
DEVICES = {"desktop", "mobile", "unknown"}


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_session(s: Any, strict_pairing: bool = True) -> list[str]:
    errs: list[str] = []
    if not isinstance(s, dict):
        return ["session must be an object"]
    for k in s:
        if k not in TOP_KEYS:
            errs.append(f'unknown top-level field "{k}" (put extras in meta)')
    if "schema_version" in s and (s["schema_version"] != SCHEMA_VERSION or isinstance(s["schema_version"], bool)):
        errs.append("schema_version must be 1")
    for f in ("session_id", "user_id"):
        v = s.get(f)
        if not isinstance(v, str) or not v.strip():
            errs.append(f"{f} must be a non-empty string")
        elif len(v) > 128:
            errs.append(f"{f} is longer than 128 characters")
    if "source" in s and not isinstance(s["source"], str):
        errs.append("source must be a string")
    if "device" in s and not (isinstance(s["device"], str) and s["device"] in DEVICES):
        errs.append('device must be "desktop", "mobile" or "unknown"')
    if "prompt" in s and s["prompt"] is not None and not isinstance(s["prompt"], str):
        errs.append("prompt must be a string or null")
    if "meta" in s and not isinstance(s["meta"], dict):
        errs.append("meta must be an object")
    events = s.get("events")
    if not isinstance(events, list):
        return errs + ["events must be a list"]
    if len(events) < 2:
        errs.append("events needs at least 2 entries")
    if len(events) > MAX_EVENTS:
        return errs + [f"more than {MAX_EVENTS} events"]

    down: dict[str, bool] = {}
    last_t = -math.inf
    for i, e in enumerate(events):
        if not isinstance(e, dict):
            errs.append(f"events[{i}] must be an object")
            continue
        for k in e:
            if k not in EVENT_KEYS:
                errs.append(f'events[{i}] has unknown field "{k}"')
        typ, code, t = e.get("type"), e.get("code"), e.get("t")
        if typ not in ("down", "up"):
            errs.append(f'events[{i}].type must be "down" or "up"')
        if not isinstance(code, str) or (strict_pairing and not code):
            errs.append(f"events[{i}].code must be a non-empty string")
        if "key" in e and e["key"] is not None and not isinstance(e["key"], str):
            errs.append(f"events[{i}].key must be a string or null")
        if "repeat" in e and not isinstance(e["repeat"], bool):
            errs.append(f"events[{i}].repeat must be a boolean")
        if not _is_num(t) or (strict_pairing and t < 0):
            errs.append(f"events[{i}].t must be a finite number" + (" >= 0" if strict_pairing else ""))
            continue
        if t < last_t:
            errs.append(f"events[{i}].t goes back in time ({t} < {last_t})")
        last_t = t
        if not strict_pairing or not isinstance(code, str) or e.get("repeat") is True:
            continue
        is_down = down.get(code, False)
        if typ == "down" and is_down:
            errs.append(f"events[{i}]: {code} pressed again before it was released")
        if typ == "up" and not is_down:
            errs.append(f"events[{i}]: {code} released without being pressed")
        down[code] = typ == "down"
    if strict_pairing:
        errs += [f"{code} is never released" for code, d in down.items() if d]
        syn = s.get("meta", {}).get("synthetic_up") if isinstance(s.get("meta"), dict) else None
        if syn is not None:
            if not isinstance(syn, list):
                errs.append("meta.synthetic_up must be a list")
            else:
                for i in syn:
                    ok = isinstance(i, int) and 0 <= i < len(events) and isinstance(events[i], dict)
                    if not ok or events[i].get("type") != "up":
                        errs.append(f'meta.synthetic_up names {i}, which is not an "up" event')
    return errs


@dataclass
class Press:
    code: str
    key: str | None
    down: float
    up: float
    synthetic: bool = False

    @property
    def hold(self) -> float:
        return self.up - self.down


def presses(events: list[dict], synthetic_up: list[int] | None = None) -> list[Press]:
    """Pair downs with ups, in press order. Assumes strict pairing."""
    syn = set(synthetic_up or [])
    open_: dict[str, int] = {}
    out: list[Press] = []
    for idx, e in enumerate(events):
        if e.get("repeat"):
            continue
        if e["type"] == "down":
            open_[e["code"]] = len(out)
            out.append(Press(e["code"], e.get("key"), e["t"], math.nan))
        else:
            i = open_.pop(e["code"], None)
            if i is None:
                continue
            out[i].up = e["t"]
            out[i].synthetic = idx in syn
    return out
