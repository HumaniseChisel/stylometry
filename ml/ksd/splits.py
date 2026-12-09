"""User-disjoint splits (spec 2).

A splits file is JSON: {"train": [user_id...], "val": [...], "test": [...],
"seed": int, "source": str}. No user appears in two parts, so val/test
measure open-set verification of people the model never saw.

For KVC, the official protocol already fixes this: train/val come from the
dev set, and the evaluation subjects live only in the hidden test sessions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .store import KeystrokeStore


def make_splits(user_ids, val_frac: float = 0.1, test_frac: float = 0.1,
                seed: int = 0, n_val: int | None = None, n_test: int | None = None,
                source: str = "") -> dict:
    users = np.array(sorted(set(map(str, user_ids))))
    rng = np.random.default_rng(seed)
    rng.shuffle(users)
    nt = n_test if n_test is not None else int(round(len(users) * test_frac))
    nv = n_val if n_val is not None else int(round(len(users) * val_frac))
    return {"test": sorted(users[:nt].tolist()), "val": sorted(users[nt:nt + nv].tolist()),
            "train": sorted(users[nt + nv:].tolist()), "seed": seed, "source": source}


def check_disjoint(splits: dict) -> None:
    parts = [set(splits[k]) for k in ("train", "val", "test")]
    for i in range(3):
        for j in range(i + 1, 3):
            inter = parts[i] & parts[j]
            if inter:
                raise ValueError(f"splits overlap on {len(inter)} users, e.g. {next(iter(inter))}")


def save_splits(splits: dict, path: str | Path) -> None:
    check_disjoint(splits)
    Path(path).write_text(json.dumps(splits, indent=1))


def load_splits(path: str | Path) -> dict:
    s = json.loads(Path(path).read_text())
    check_disjoint(s)
    return s


def split_store(store: KeystrokeStore, splits: dict) -> dict[str, np.ndarray]:
    """Session indices for each part."""
    out = {}
    for k in ("train", "val", "test"):
        out[k] = np.flatnonzero(np.isin(store.user_ids, np.array(splits[k], dtype=store.user_ids.dtype)))
    return out
