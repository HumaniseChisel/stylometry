"""The shared raw-event session format (spec 1).

    {"session_id": str, "user_id": str, "device"?: str,
     "events": [{"type": "down"|"up", "code": str, "key": str, "t": float_ms}, ...],
     "meta"?: {...}}

Events are time ordered; key overlaps (rollover) are allowed. Everything
downstream works on *keystrokes*: a down paired with its matching up. This
module validates sessions, pairs events into keystrokes and builds sessions
from (press, release, code) triples, which is what most datasets ship.
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from .keys import code_id

Session = dict[str, Any]


class SchemaError(ValueError):
    pass


def validate(s: Session) -> None:
    for f in ("session_id", "user_id", "events"):
        if f not in s:
            raise SchemaError(f"missing field {f!r}")
    last = -math.inf
    for i, e in enumerate(s["events"]):
        if e.get("type") not in ("down", "up"):
            raise SchemaError(f"event {i}: bad type {e.get('type')!r}")
        if not isinstance(e.get("code"), str):
            raise SchemaError(f"event {i}: code must be a string")
        t = e.get("t")
        if not isinstance(t, (int, float)) or not math.isfinite(t):
            raise SchemaError(f"event {i}: bad t {t!r}")
        if t < last:
            raise SchemaError(f"event {i}: events not time ordered")
        last = t


@dataclass
class Keystrokes:
    """One session as paired keystrokes, sorted by press time."""
    press: np.ndarray    # float64 ms
    release: np.ndarray  # float64 ms; NaN when the key-up was never seen
    code: np.ndarray     # int32 vocabulary ids

    def __len__(self) -> int:
        return len(self.press)


def pair_events(events: list[dict]) -> Keystrokes:
    """Pair downs with ups.

    A down for a code that is already held is an OS auto-repeat and is
    dropped. An up with no open down is ignored. A down whose up never comes
    gets release = NaN (feature code imputes it).
    """
    open_: dict[str, int] = {}
    press: list[float] = []
    release: list[float] = []
    codes: list[int] = []
    for e in events:
        c = e["code"]
        if e["type"] == "down":
            if c in open_:
                continue
            open_[c] = len(press)
            press.append(float(e["t"]))
            release.append(math.nan)
            codes.append(code_id(c))
        else:
            j = open_.pop(c, None)
            if j is not None:
                release[j] = float(e["t"])
    p = np.asarray(press, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    return Keystrokes(p[order], np.asarray(release, dtype=np.float64)[order],
                      np.asarray(codes, dtype=np.int32)[order])


def events_from_triples(press: Iterable[float], release: Iterable[float],
                        codes: Iterable[str], keys: Iterable[str] | None = None) -> list[dict]:
    """Build a time-ordered event list from per-keystroke (press, release, code)."""
    ev: list[tuple[float, int, dict]] = []
    keys = list(keys) if keys is not None else None
    for i, (p, r, c) in enumerate(zip(press, release, codes)):
        k = keys[i] if keys is not None else ""
        p = round(float(p), 3)
        ev.append((p, 0, {"type": "down", "code": c, "key": k, "t": p}))
        if r is not None and math.isfinite(r):
            # an up can never precede its down
            r = round(max(float(r), p), 3)
            ev.append((r, 1, {"type": "up", "code": c, "key": k, "t": r}))
    ev.sort(key=lambda x: (x[0], x[1]))
    return [e for _, _, e in ev]


def make_session(session_id: str, user_id: str, events: list[dict],
                 device: str | None = None, **meta: Any) -> Session:
    s: Session = {"session_id": session_id, "user_id": user_id, "events": events}
    if device:
        s["device"] = device
    if meta:
        s["meta"] = meta
    return s


def write_jsonl(sessions: Iterable[Session], path: str | Path) -> int:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(path, "wt", encoding="utf-8") as f:
        for s in sessions:
            f.write(json.dumps(s, separators=(",", ":")) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[Session]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
