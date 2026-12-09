"""The repo's own samples: site-v1 logs (`{name, keystrokeLogs}`) or spec-1
sessions, in a tree such as data/site-v1/<user>/<session>.json.

Uses `keystroke.schema.iter_sessions`, which converts v1 logs exactly
(down time + hold time); user ids get a `site:` prefix so they never collide
with public datasets.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

from ...schema import Session
from ...schema import iter_sessions as _iter
from ..store import KeystrokeStore, StoreBuilder


def iter_sessions(root: str | Path) -> Iterator[Session]:
    for s in _iter(root):
        if not s.user_id.startswith("site:"):
            s.user_id = f"site:{s.user_id}"
        yield s


def to_store(root: str | Path) -> KeystrokeStore:
    b = StoreBuilder()
    for s in iter_sessions(root):
        b.add_session(s)
    return b.build()
