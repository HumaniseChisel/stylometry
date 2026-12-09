"""Session I/O, validation and splits.

Session JSON (project spec 1)::

    {"session_id": str, "user_id": str, "device": str (optional),
     "events": [{"type": "down"|"up", "code": KeyboardEvent.code,
                 "key": KeyboardEvent.key, "t": float ms}, ...]}

Events are time-ordered; key overlaps (rollover) are allowed.

Splits file (project spec 2)::

    {"train": [user_id, ...], "val": [...], "test": [...]}

Extra top-level keys (e.g. "meta", "seed") are ignored. The test users must be
disjoint from train and val users (open-set protocol).
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import numpy as np

Session = Dict

__all__ = [
    "Session",
    "validate_session",
    "load_sessions",
    "group_by_user",
    "load_splits",
    "save_splits",
    "make_splits",
    "from_legacy_v1",
]


def validate_session(s: Mapping, strict: bool = True) -> List[str]:
    """Return a list of problems (empty when the session follows the spec)."""
    problems = []
    for k in ("session_id", "user_id", "events"):
        if k not in s:
            problems.append(f"missing key {k!r}")
    if problems:
        return problems
    ev = s["events"]
    if not isinstance(ev, list) or not ev:
        return ["events must be a non-empty list"]
    last_t = -np.inf
    for n, e in enumerate(ev):
        if e.get("type") not in ("down", "up"):
            problems.append(f"event {n}: type must be 'down' or 'up'")
        t = e.get("t")
        if not isinstance(t, (int, float)) or not np.isfinite(t):
            problems.append(f"event {n}: t must be a finite number")
            continue
        if strict and t < last_t:
            problems.append(f"event {n}: events are not time-ordered")
        last_t = max(last_t, t)
        if strict and "code" not in e and "key" not in e:
            problems.append(f"event {n}: needs 'code' or 'key'")
        if len(problems) > 20:
            problems.append("...")
            break
    return problems


def _iter_json_records(path: Path) -> Iterator[Session]:
    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    with open(path) as f:
        obj = json.load(f)
    if isinstance(obj, list):
        yield from obj
    elif isinstance(obj, dict) and "sessions" in obj and isinstance(obj["sessions"], list):
        yield from obj["sessions"]
    else:
        yield obj


def load_sessions(
    paths: Sequence[str | os.PathLike] | str | os.PathLike,
    validate: bool = True,
    users: Optional[Iterable[str]] = None,
) -> List[Session]:
    """Load sessions from JSON / JSONL files or directories (searched recursively;
    files named ``splits*`` or ``user_meta*`` are skipped)."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files: List[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(
                q for q in p.rglob("*")
                if q.suffix in (".json", ".jsonl") and not q.name.startswith(("splits", "user_meta"))
            )
        else:
            files.append(p)
    wanted = set(map(str, users)) if users is not None else None
    out: List[Session] = []
    seen = set()
    for f in files:
        for s in _iter_json_records(f):
            if wanted is not None and str(s.get("user_id")) not in wanted:
                continue
            if validate:
                probs = validate_session(s)
                if probs:
                    raise ValueError(f"{f}: session {s.get('session_id')!r}: {probs[:3]}")
            sid = str(s["session_id"])
            if sid in seen:
                raise ValueError(f"duplicate session_id {sid!r} ({f})")
            seen.add(sid)
            out.append(s)
    return out


def group_by_user(sessions: Sequence[Session]) -> "OrderedDict[str, List[Session]]":
    """Group sessions by user, preserving the input order within each user."""
    g: "OrderedDict[str, List[Session]]" = OrderedDict()
    for s in sessions:
        g.setdefault(str(s["user_id"]), []).append(s)
    return g


def load_splits(path: str | os.PathLike, check_disjoint: bool = True) -> Dict[str, List[str]]:
    with open(path) as f:
        obj = json.load(f)
    splits = {k: [str(u) for u in obj.get(k, [])] for k in ("train", "val", "test")}
    if check_disjoint:
        test = set(splits["test"])
        for other in ("train", "val"):
            inter = test & set(splits[other])
            if inter:
                raise ValueError(
                    f"open-set violation: {len(inter)} test users also in {other} "
                    f"(e.g. {sorted(inter)[:3]})"
                )
        if set(splits["train"]) & set(splits["val"]):
            raise ValueError("train and val users overlap")
    return splits


def save_splits(splits: Mapping[str, Sequence[str]], path: str | os.PathLike, **meta) -> None:
    obj = {k: list(map(str, splits.get(k, []))) for k in ("train", "val", "test")}
    if meta:
        obj["meta"] = meta
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def make_splits(
    user_ids: Iterable[str],
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    seed: int = 0,
) -> Dict[str, List[str]]:
    """Deterministic user-disjoint split (same seed + same users = same split)."""
    users = sorted(set(map(str, user_ids)))
    rng = np.random.default_rng(seed)
    perm = [users[i] for i in rng.permutation(len(users))]
    n_test = int(round(test_frac * len(users)))
    n_val = int(round(val_frac * len(users)))
    return {
        "test": sorted(perm[:n_test]),
        "val": sorted(perm[n_test : n_test + n_val]),
        "train": sorted(perm[n_test + n_val :]),
    }


def from_legacy_v1(obj: Mapping, session_id: str, user_id: Optional[str] = None) -> Session:
    """Convert a v1 capture file (``{"name", "keystrokeLogs": [{key, keyDownTime,
    holdTime, flightTime}]}``) to the session spec. v1 had no ``code``; we keep
    ``key`` and leave ``code`` empty."""
    events = []
    for k in obj["keystrokeLogs"]:
        t0 = float(k["keyDownTime"])
        events.append({"type": "down", "code": "", "key": k["key"], "t": t0})
        events.append({"type": "up", "code": "", "key": k["key"], "t": t0 + float(k["holdTime"])})
    events.sort(key=lambda e: (e["t"], e["type"] == "down"))
    return {
        "session_id": session_id,
        "user_id": user_id if user_id is not None else str(obj.get("name")),
        "device": "desktop",
        "events": events,
    }
