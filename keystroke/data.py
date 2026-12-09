"""Load sessions into per-user featurised arrays for training/eval."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .features import N_FEATURES, featurize
from .schema import Session, iter_sessions


@dataclass
class UserSessions:
    """All sessions of one user, featurised to a fixed max length (crops taken at train time)."""
    x: np.ndarray       # [S, Lmax, F]
    codes: np.ndarray   # [S, Lmax]
    mask: np.ndarray    # [S, Lmax]

    def __len__(self) -> int:
        return len(self.x)


def group_by_user(sessions: Iterable[Session], max_len: int, min_keys: int = 10,
                  min_sessions: int = 2) -> dict[str, UserSessions]:
    tmp: dict[str, list] = defaultdict(list)
    for s in sessions:
        f = featurize(s, max_len)
        if f["mask"].sum() >= min_keys:
            tmp[s.user_id].append(f)
    out = {}
    for u, fs in tmp.items():
        if len(fs) >= min_sessions:
            out[u] = UserSessions(*(np.stack([f[k] for f in fs]) for k in ("x", "codes", "mask")))
    return out


def load_users(path: str | Path, max_len: int, **kw) -> dict[str, UserSessions]:
    return group_by_user(iter_sessions(path), max_len, **kw)


def save_cache(users: dict[str, UserSessions], path: str | Path) -> None:
    ids = sorted(users)
    np.savez_compressed(path, ids=np.array(ids),
                        counts=np.array([len(users[u]) for u in ids]),
                        x=np.concatenate([users[u].x for u in ids]).astype(np.float16),
                        codes=np.concatenate([users[u].codes for u in ids]).astype(np.int16),
                        mask=np.concatenate([users[u].mask for u in ids]))


def load_cache(path: str | Path) -> dict[str, UserSessions]:
    z = np.load(path)
    out, o = {}, 0
    for u, c in zip(z["ids"], z["counts"]):
        out[str(u)] = UserSessions(z["x"][o:o + c].astype(np.float32), z["codes"][o:o + c].astype(np.int64),
                                   z["mask"][o:o + c])
        o += c
    return out


def split_users(users: list[str], val: int, test: int, seed: int = 0) -> dict[str, list[str]]:
    u = sorted(users)
    random.Random(seed).shuffle(u)
    return {"test": sorted(u[:test]), "val": sorted(u[test:test + val]), "train": sorted(u[test + val:])}


def load_split(path: str | Path) -> dict[str, list[str]]:
    d = json.loads(Path(path).read_text())
    assert not (set(d["train"]) & set(d["test"])) and not (set(d["val"]) & set(d["test"]))
    return d
