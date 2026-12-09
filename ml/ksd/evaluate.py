"""Evaluate a checkpoint on one split part.

    python -m ksd.evaluate --store data/cmu.npz --splits data/cmu_splits.json \
        --ckpt runs/x/best.pt --part test --out runs/x/test_metrics.json

Reports, for k = 1 and 5 enrollment sessions: global EER, mean per-user EER,
FRR at FAR = 1%, and 1:N rank-1 identification among the part's users.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .embed import Embedder
from .metrics import identification_rank1, summary
from .splits import load_splits, split_store
from .store import KeystrokeStore


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--part", default="test")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--impostor-users", type=int, default=None,
                    help="cap impostor users per template (sampled); default all")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    store = KeystrokeStore.concat([KeystrokeStore.load(p) for p in a.store])
    idx = split_store(store, load_splits(a.splits))[a.part]
    E = Embedder.load(a.ckpt).embed(store.subset(idx))
    users = store.user_ids[idx]
    res = {"part": a.part, "n_sessions": int(len(idx)), "n_users": int(len(np.unique(users))),
           "verification": summary(E, users, ks=a.ks, n_impostor_users=a.impostor_users),
           "rank1": {f"k{k}": identification_rank1(E, users, k) for k in a.ks}}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
