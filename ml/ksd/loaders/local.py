"""The repo's own samples: backend/model/src/model/data/<user>/<uuid>.json.

v1 format: {"name", "keystrokeLogs": [{"key", "keyDownTime", "holdTime",
"flightTime"}]}. Files already in the shared schema (with "events") pass through.
v1 logged neither `code` nor raw key-ups, so the code is inferred from the
character (US layout) and the release is keyDownTime + holdTime.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from ..keys import char_to_code
from ..schema import Session, events_from_triples, make_session, validate
from ..store import KeystrokeStore, StoreBuilder


def _from_v1(obj: dict, sid: str, uid: str) -> Session:
    logs = obj.get("keystrokeLogs", [])
    press = [float(l["keyDownTime"]) for l in logs]
    release = [float(l["keyDownTime"]) + float(l.get("holdTime", 0.0)) for l in logs]
    keys = [l.get("key", "") for l in logs]
    codes = [char_to_code(k)[0] for k in keys]
    return make_session(sid, uid, events_from_triples(press, release, codes, keys),
                        device="desktop", dataset="local", format="v1")


def iter_sessions(root: str | Path) -> Iterator[Session]:
    root = Path(root)
    for f in sorted(root.glob("*/*.json")):
        obj = json.loads(f.read_text())
        uid = f"local:{f.parent.name}"
        sid = f"local:{f.parent.name}/{f.stem}"
        if "events" in obj:
            obj.setdefault("session_id", sid)
            obj.setdefault("user_id", uid)
            validate(obj)
            yield obj
        else:
            yield _from_v1(obj, sid, uid)


def to_store(root: str | Path) -> KeystrokeStore:
    b = StoreBuilder()
    for s in iter_sessions(root):
        b.add_session(s)
    return b.build()
