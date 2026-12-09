"""Build packed stores (+ JSONL samples and splits) from raw datasets.

    python -m keystroke.datasets.prepare local --src backend/model/src/model/data --out data/stores/local.npz
    python -m keystroke.datasets.prepare cmu   --src data/raw/cmu/DSL-StrongPasswordData.csv --out data/stores/cmu.npz --splits splits/cmu.json
    python -m keystroke.datasets.prepare bksd  --src data/raw/bksd --out data/stores/bksd.npz
    python -m keystroke.datasets.prepare aalto --src data/raw/aalto/Keystrokes.zip --out data/stores/aalto_desktop.npz [--device mobile]
    python -m keystroke.datasets.prepare kvc   --src data/raw/kvc/desktop --out data/stores/kvc_desktop_dev.npz --scenario desktop

Add --splits PATH to write a user-disjoint splits file, and --jsonl PATH to
also dump the sessions in the shared JSON schema.
"""
from __future__ import annotations

import argparse
import json
from itertools import islice

import numpy as np

from .. import splits as S
from ..schema import write_jsonl
from .loaders import LOADERS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(LOADERS))
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="desktop")
    ap.add_argument("--scenario", default="desktop")
    ap.add_argument("--part", default="dev")
    ap.add_argument("--max-participants", type=int)
    ap.add_argument("--splits")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--n-val", type=int)
    ap.add_argument("--n-test", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jsonl")
    ap.add_argument("--jsonl-limit", type=int)
    a = ap.parse_args(argv)

    mod = LOADERS[a.dataset]
    kw = {}
    if a.dataset == "aalto":
        kw = {"device": a.device, "max_participants": a.max_participants}
    elif a.dataset == "kvc":
        kw = {"scenario": a.scenario, "part": a.part}
    store = mod.to_store(a.src, **kw)
    store.save(a.out)
    lens = store.lengths()
    users, counts = np.unique(store.user_ids, return_counts=True)
    print(json.dumps({"sessions": len(store), "users": len(users), "keystrokes": int(lens.sum()),
                      "keys_per_session_median": float(np.median(lens)) if len(lens) else 0,
                      "sessions_per_user_median": float(np.median(counts)) if len(counts) else 0}))
    if a.splits:
        sp = S.make(users, a.val_frac, a.test_frac, a.seed, a.n_val, a.n_test, dataset=a.dataset)
        S.save(sp, a.splits)
        print({k: len(sp[k]) for k in ("train", "val", "test")})
    if a.jsonl:
        it = mod.iter_sessions(a.src, **kw)
        n = write_jsonl(islice(it, a.jsonl_limit) if a.jsonl_limit else it, a.jsonl)
        print(f"wrote {n} sessions to {a.jsonl}")


if __name__ == "__main__":
    main()
