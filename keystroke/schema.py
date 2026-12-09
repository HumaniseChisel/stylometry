"""Spec 1: raw keystroke event schema. Parse, validate, convert legacy site logs.

Usage: python -m keystroke.schema FILE_OR_DIR [...]   # validates, prints a summary
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "docs" / "specs" / "event-schema.json"
SCHEMA_VERSION = 1


@dataclass
class Event:
    type: str  # "down" | "up"
    code: str
    t: float
    key: str | None = None
    repeat: bool = False


@dataclass
class Session:
    session_id: str
    user_id: str
    events: list[Event]
    source: str = "unknown"
    device: str = "unknown"
    prompt: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    # -- (de)serialisation -------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Session":
        evs = [
            Event(type=e["type"], code=e["code"], t=float(e["t"]), key=e.get("key"),
                  repeat=bool(e.get("repeat", False)))
            for e in d["events"]
        ]
        evs.sort(key=lambda e: e.t)  # stable: ties keep emission order
        return cls(session_id=str(d["session_id"]), user_id=str(d["user_id"]), events=evs,
                   source=d.get("source", "unknown"), device=d.get("device", "unknown"),
                   prompt=d.get("prompt"), meta=d.get("meta") or {})

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "session_id": self.session_id,
            "user_id": self.user_id, "source": self.source, "device": self.device,
            "prompt": self.prompt,
            "events": [{"type": e.type, "code": e.code, "key": e.key, "t": e.t,
                        **({"repeat": True} if e.repeat else {})} for e in self.events],
        }
        if self.meta:
            out["meta"] = self.meta
        return out


# -- validation --------------------------------------------------------------
def validate(d: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty = valid). Uses jsonschema if installed."""
    problems: list[str] = []
    try:
        import jsonschema  # type: ignore

        schema = json.loads(SCHEMA_PATH.read_text())
        v = jsonschema.Draft202012Validator(schema)
        problems += [f"{'/'.join(map(str, e.path))}: {e.message}" for e in v.iter_errors(d)]
    except ImportError:  # minimal fallback
        for k in ("session_id", "user_id", "events"):
            if k not in d:
                problems.append(f"missing {k}")
    events = d.get("events")
    if isinstance(events, list):
        ts = [e.get("t") if isinstance(e, dict) else None for e in events]
        num = [t for t in ts if isinstance(t, (int, float)) and not isinstance(t, bool)]
        if len(num) != len(ts):
            problems.append("every event needs a numeric t")
        if any(b < a for a, b in zip(num, num[1:])):
            problems.append("events are not sorted by t")
    return problems


# -- legacy (site v1) conversion ------------------------------------------------
_PUNCT_CODES = {" ": "Space", ".": "Period", ",": "Comma", "-": "Minus", "'": "Quote",
                ";": "Semicolon", "/": "Slash", "Enter": "Enter", "Backspace": "Backspace",
                "Shift": "ShiftLeft"}


def key_to_code(key: str) -> str:
    """Best-effort KeyboardEvent.key -> .code for legacy logs (US layout)."""
    if len(key) == 1 and key.isalpha():
        return "Key" + key.upper()
    if len(key) == 1 and key.isdigit():
        return "Digit" + key
    return _PUNCT_CODES.get(key, "Unidentified")


def from_legacy_site(d: dict[str, Any], session_id: str, prompt: str | None = None) -> Session:
    """Convert a v1 site log ({name, keystrokeLogs:[{key,keyDownTime,holdTime,flightTime}]}).

    Down times and hold times were recorded correctly, so down/up events are recovered
    exactly; the broken flightTime field is ignored (it is recomputed from events).
    """
    events: list[Event] = []
    for k in d["keystrokeLogs"]:
        code = key_to_code(k["key"])
        t0 = float(k["keyDownTime"])
        events.append(Event("down", code, t0, k["key"]))
        if k.get("holdTime") is not None:
            events.append(Event("up", code, t0 + float(k["holdTime"]), k["key"]))
    events.sort(key=lambda e: e.t)
    return Session(session_id=session_id, user_id=str(d["name"]), events=events,
                   source="site-v1", device="desktop", prompt=prompt)


# -- IO ----------------------------------------------------------------------
def iter_sessions(path: str | Path) -> Iterator[Session]:
    """Yield sessions from a .json file, a .jsonl file, or a directory tree of them."""
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.suffix in (".json", ".jsonl"):
                yield from iter_sessions(f)
        return
    if p.suffix == ".jsonl":
        with p.open() as fh:
            for line in fh:
                if line.strip():
                    yield Session.from_dict(json.loads(line))
        return
    d = json.loads(p.read_text())
    if "keystrokeLogs" in d:
        yield from_legacy_site(d, session_id=p.stem)
    else:
        yield Session.from_dict(d)


def write_jsonl(sessions: Iterable[Session], path: str | Path) -> int:
    n = 0
    with Path(path).open("w") as fh:
        for s in sessions:
            fh.write(json.dumps(s.to_dict(), separators=(",", ":")) + "\n")
            n += 1
    return n


def _main(argv: list[str]) -> int:
    bad = 0
    for arg in argv:
        p = Path(arg)
        files = [f for f in p.rglob("*") if f.suffix in (".json", ".jsonl")] if p.is_dir() else [p]
        for f in files:
            lines = f.read_text().splitlines() if f.suffix == ".jsonl" else [f.read_text()]
            for i, line in enumerate(lines):
                d = json.loads(line)
                if "keystrokeLogs" in d:
                    d = from_legacy_site(d, f.stem).to_dict()
                probs = validate(d)
                if probs:
                    bad += 1
                    print(f"{f}:{i}: " + "; ".join(probs[:3]))
    print("invalid sessions:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
