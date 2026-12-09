"""Evaluate a checkpoint on one split part with the eval harness (spec 3).

    python -m keystroke.typenet.evaluate --store data/stores/cmu.npz --splits splits/cmu.json \
        --ckpt runs/x/best.pt --part test --out runs/x/test_metrics.json

Runs `keystroke.eval.protocol.evaluate_embeddings` on the part's users (k = 1
and 5 enrollment sessions by default) and prints, per k: global EER, mean
per-user EER, FNMR at FMR 0.1% / 1% / 10% and rank-1 identification. With
--norms snorm and so on, train users serve as the cohort: by default one
template per user (mean of its embeddings), so that AS-norm's top-k cohort
scores come from k different people rather than k sessions of one person.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import splits as S
from ..datasets.store import KeystrokeStore, store_features
from ..eval.protocol import EvalConfig, evaluate_embeddings
from .embedder import TypeNetEmbedder, embed_indices


def headline(res: dict) -> dict:
    out = {}
    for k, by_norm in res["results"].items():
        for norm, r in by_norm.items():
            v = r.get("verification", {})
            out[f"{k}/{norm}"] = {
                "eer": v.get("eer"),
                "mean_user_eer": r.get("per_user", {}).get("mean_eer"),
                **{k2: v[k2] for k2 in v if k2.startswith("fnmr@") and not k2.endswith("_resolvable")},
                "rank1": r.get("identification", {}).get("rank1"),
            }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--part", default="test")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--norms", nargs="+", default=["none"])
    ap.add_argument("--max-probes", type=int, default=10)
    ap.add_argument("--cohort-users", type=int, default=500)
    ap.add_argument("--cohort-mode", choices=["templates", "sessions"], default="templates")
    ap.add_argument("--asnorm-top-k", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    store = KeystrokeStore.concat([KeystrokeStore.load(p) for p in a.store])
    parts = S.indices(store.user_ids, S.load(a.splits))
    emb = TypeNetEmbedder.load(a.ckpt, device=a.device)
    feats = store_features(store)
    idx = parts[a.part]
    E = embed_indices(emb.model, store, feats, idx, emb.max_len)
    cohort = None
    if any(n != "none" for n in a.norms):
        tr = parts["train"]
        users = np.unique(store.user_ids[tr])
        keep = np.random.default_rng(0).choice(users, min(a.cohort_users, len(users)), replace=False)
        tr = tr[np.isin(store.user_ids[tr], keep)]
        cohort = embed_indices(emb.model, store, feats, tr, emb.max_len)
        if a.cohort_mode == "templates":
            cu, inv = np.unique(store.user_ids[tr], return_inverse=True)
            T = np.zeros((len(cu), cohort.shape[1]))
            np.add.at(T, inv, cohort)
            cohort = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    cfg = EvalConfig(ks=tuple(a.ks), norms=tuple(a.norms), max_probes_per_user=a.max_probes,
                     asnorm_top_k=a.asnorm_top_k)
    res = evaluate_embeddings(E, store.user_ids[idx].tolist(), cfg, cohort=cohort)
    summary = {"ckpt": a.ckpt, "cohort": None if cohort is None else
               {"mode": a.cohort_mode, "size": int(len(cohort)), "asnorm_top_k": a.asnorm_top_k}, "part": a.part, "n_sessions": int(len(idx)),
               "n_users": int(len(np.unique(store.user_ids[idx]))), "headline": headline(res)}
    print(json.dumps(summary, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({**summary, "full": res}, indent=1, default=str))


if __name__ == "__main__":
    main()
