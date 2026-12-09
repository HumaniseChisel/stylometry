"""User-disjoint splits (spec 2): splits/<dataset>.json

    {"dataset": "cmu", "seed": 0, "train": [...], "val": [...], "test": [...]}

No user appears in two parts, so val and test measure open-set verification
of people the model never saw. `check` raises if parts overlap.

    python -m keystroke.splits check splits/cmu.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PARTS = ("train", "val", "test")


def make(user_ids, val_frac: float = 0.1, test_frac: float = 0.1, seed: int = 0,
         n_val: int | None = None, n_test: int | None = None, dataset: str = "") -> dict:
    users = np.array(sorted(set(map(str, user_ids))))
    np.random.default_rng(seed).shuffle(users)
    nt = n_test if n_test is not None else int(round(len(users) * test_frac))
    nv = n_val if n_val is not None else int(round(len(users) * val_frac))
    if nt + nv > len(users):
        raise ValueError(f"{nt} test + {nv} val users requested but only {len(users)} exist")
    return {"dataset": dataset, "seed": seed, "train": sorted(users[nt + nv:].tolist()),
            "val": sorted(users[nt:nt + nv].tolist()), "test": sorted(users[:nt].tolist())}


def check(splits: dict) -> None:
    sets = {k: set(splits.get(k, [])) for k in PARTS}
    for i, a in enumerate(PARTS):
        for b in PARTS[i + 1:]:
            inter = sets[a] & sets[b]
            if inter:
                raise ValueError(f"{a} and {b} share {len(inter)} users, e.g. {sorted(inter)[0]!r}")


def save(splits: dict, path: str | Path) -> None:
    check(splits)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=1))


def load(path: str | Path) -> dict:
    s = json.loads(Path(path).read_text())
    check(s)
    return s


def indices(user_ids: np.ndarray, splits: dict) -> dict[str, np.ndarray]:
    """Session indices of each part, given the owner of every session."""
    user_ids = np.asarray(user_ids)
    return {k: np.flatnonzero(np.isin(user_ids, np.asarray(splits.get(k, []), dtype=user_ids.dtype)))
            for k in PARTS}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        s = load(sys.argv[2])
        print({k: len(s.get(k, [])) for k in PARTS}, "disjoint")
    else:
        print(__doc__)
