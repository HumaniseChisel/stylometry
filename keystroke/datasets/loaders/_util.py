from __future__ import annotations

import math
from typing import Iterable

from ...schema import Event, Session


def events_from_triples(press: Iterable[float], release: Iterable[float], codes: Iterable[str],
                        keys: Iterable[str | None] | None = None) -> list[Event]:
    """Time-ordered down/up events from per-keystroke (press, release, code)."""
    keys = list(keys) if keys is not None else None
    ev: list[tuple[float, int, Event]] = []
    for i, (p, r, c) in enumerate(zip(press, release, codes)):
        k = keys[i] if keys is not None else None
        p = round(float(p), 3)
        ev.append((p, 0, Event("down", c, p, k)))
        if r is not None and math.isfinite(float(r)):
            r = round(max(float(r), p), 3)  # an up never precedes its down
            ev.append((r, 1, Event("up", c, r, k)))
    ev.sort(key=lambda x: (x[0], x[1]))
    return [e for _, _, e in ev]


def session(session_id, user_id, press, release, codes, keys=None, *, source, device,
            prompt=None, **meta) -> Session:
    return Session(session_id=str(session_id), user_id=str(user_id),
                   events=events_from_triples(press, release, codes, keys),
                   source=source, device=device, prompt=prompt, meta=meta)
