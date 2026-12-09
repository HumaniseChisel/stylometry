"""Convert between the v1 sample format and the raw session format.

v1 sample: {"name": str, "keystrokeLogs": [{"key", "keyDownTime", "holdTime", "flightTime"}]}

What v1 kept and what it lost:
- keyDownTime and holdTime give the exact press and release time of every logged key, so
  overlapping presses (negative flight) are fully recoverable even though the stored
  flightTime was clamped to 0. flightTime itself is ignored here.
- Only correct characters of the prompt were logged. Shift, Backspace, wrong keys,
  auto-repeat and keys the page rejected were never recorded and cannot be recovered.
- event.code was not stored. It is inferred from the character assuming a US QWERTY
  layout (exact for the a-z/space pangram; marked in meta.legacy.code_inferred).
- Some samples hold a stale press left over from an earlier attempt (hold of several
  seconds, pressed before the sentence started). Those are dropped.
- Many samples stop before the last key or two ("...lazy do"): the page sent them before
  those keys were released. The missing keys cannot be recovered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .schema import SCHEMA_VERSION, presses

PANGRAM = "the quick brown fox jumps over the lazy dog"
STALE_HOLD_MS = 1000.0

_US_SHIFTED = {
    "!": "Digit1", "@": "Digit2", "#": "Digit3", "$": "Digit4", "%": "Digit5",
    "^": "Digit6", "&": "Digit7", "*": "Digit8", "(": "Digit9", ")": "Digit0",
    "_": "Minus", "+": "Equal", "{": "BracketLeft", "}": "BracketRight", "|": "Backslash",
    ":": "Semicolon", '"': "Quote", "<": "Comma", ">": "Period", "?": "Slash", "~": "Backquote",
}
_US_PLAIN = {
    "-": "Minus", "=": "Equal", "[": "BracketLeft", "]": "BracketRight", "\\": "Backslash",
    ";": "Semicolon", "'": "Quote", ",": "Comma", ".": "Period", "/": "Slash", "`": "Backquote",
    " ": "Space", "Enter": "Enter", "Tab": "Tab", "Backspace": "Backspace",
}


def key_to_code(key: str) -> str:
    """Best guess at KeyboardEvent.code for a key value on a US QWERTY layout."""
    if len(key) == 1 and key.isascii() and key.isalpha():
        return "Key" + key.upper()
    if len(key) == 1 and key.isdigit():
        return "Digit" + key
    return _US_PLAIN.get(key) or _US_SHIFTED.get(key) or "Unidentified"


@dataclass
class ConversionReport:
    logs: int = 0
    presses_kept: int = 0
    dropped_no_hold: int = 0
    dropped_stale: int = 0
    dropped_self_overlap: int = 0
    stored_flight_clamped: int = 0  # stored flightTime was 0 while the real gap was negative
    overlaps_recovered: int = 0  # presses that start before the previous one ends
    reordered: bool = False  # file order differed from press order
    text: str = ""
    truncated: bool = False  # text is a strict prefix of the prompt
    matches_prompt: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _r3(x: float) -> float:
    return round(float(x), 3)


def legacy_to_session(
    sample: dict, session_id: str, user_id: str | None = None, prompt: str = PANGRAM
) -> tuple[dict, ConversionReport]:
    logs = sample.get("keystrokeLogs") or []
    user_id = user_id or sample.get("name") or "unknown"
    rep = ConversionReport(logs=len(logs))

    # Stored flight vs the real gap in file order, for the record.
    for prev, cur in zip(logs, logs[1:]):
        if "holdTime" in prev and "holdTime" in cur and cur.get("flightTime") == 0:
            real = cur["keyDownTime"] - (prev["keyDownTime"] + prev["holdTime"])
            if real < 0:
                rep.stored_flight_clamped += 1

    raw = []
    for i, e in enumerate(logs):
        hold = e.get("holdTime")
        if hold is None or not isinstance(e.get("keyDownTime"), (int, float)):
            rep.dropped_no_hold += 1
            continue
        if hold > STALE_HOLD_MS or hold < 0:
            rep.dropped_stale += 1
            continue
        down = float(e["keyDownTime"])
        raw.append((down, down + float(hold), str(e.get("key", "")), i))

    by_down = sorted(raw, key=lambda p: (p[0], p[3]))
    rep.reordered = [p[3] for p in by_down] != [p[3] for p in raw]

    # A physical key cannot be pressed again while it is still down.
    kept = []
    last_up: dict[str, float] = {}
    for p in by_down:
        code = key_to_code(p[2])
        if p[0] < last_up.get(code, -math.inf):
            rep.dropped_self_overlap += 1
            continue
        last_up[code] = p[1]
        kept.append((p[0], p[1], p[2], code))
    rep.presses_kept = len(kept)
    rep.overlaps_recovered = sum(1 for a, b in zip(kept, kept[1:]) if b[0] < a[1])

    events = []
    for n, (down, up, key, code) in enumerate(kept):
        events.append((down, 1, n, {"type": "down", "code": code, "key": key, "t": _r3(down)}))
        # An up at the same instant as its own down must come after it.
        rank = 2 if up == down else 0
        events.append((up, rank, n, {"type": "up", "code": code, "key": key, "t": _r3(up)}))
    events.sort(key=lambda x: (x[3]["t"], x[1], x[2]))

    rep.text = "".join(p[2] for p in kept)
    rep.matches_prompt = rep.text == prompt
    rep.truncated = not rep.matches_prompt and prompt.startswith(rep.text)
    if rep.truncated:
        rep.notes.append(f"missing the last {len(prompt) - len(rep.text)} character(s) of the prompt")
    elif not rep.matches_prompt:
        rep.notes.append("typed keys do not spell the prompt")

    session = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "user_id": user_id,
        "source": "site-v1",
        "device": "desktop",
        "prompt": prompt,
        "meta": {
            "task": {"mode": "fixed", "prompt_id": "pangram-1", "text": rep.text},
            "legacy": {
                "code_inferred": True,
                "layout_assumed": "US QWERTY",
                "only_correct_characters_logged": True,
                "report": rep.as_dict(),
            },
        },
        "events": [e[3] for e in events],
    }
    return session, rep


def session_to_legacy_logs(session: dict, clamp_flight: bool = True) -> list[dict]:
    """Rebuild v1-style keystrokeLogs so the old demo model can score a new session.

    Approximates how v1 data looked: one entry per printable character, in release
    order, flight = press - previous release, clamped to 0 like the v1 training data.
    Shift, Backspace and other named keys are left out because v1 never saw them.
    """
    syn = (session.get("meta") or {}).get("synthetic_up") or []
    ps = [
        p
        for p in presses(session["events"], syn)
        if isinstance(p.key, str) and len(p.key) == 1 and not math.isnan(p.up) and not p.synthetic
    ]
    ps.sort(key=lambda p: (p.up, p.down))
    out = []
    prev_up = None
    for p in ps:
        flight = 0.0 if prev_up is None else p.down - prev_up
        if clamp_flight and flight < 0:
            flight = 0.0
        out.append({"key": p.key, "keyDownTime": p.down, "holdTime": p.hold, "flightTime": flight})
        prev_up = p.up
    return out
