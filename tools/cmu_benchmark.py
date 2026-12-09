"""CMU benchmark (Killourhy & Maxion 2009) with a user-disjoint encoder.

The classic protocol, per genuine subject: enroll on reps 1-200 (sessions
1-4), score reps 201-400 as genuine and the first 5 reps of every other
subject as impostors; report the mean per-subject EER. The original paper's
best detector (scaled Manhattan) scored 0.096.

A learned encoder must not see the subjects it is tested on, so subjects are
split into 5 folds: the encoder trains on 4 folds (minus a few val users) and
the protocol runs on the held-out fold. Impostors come from the held-out fold
only ("strict"), so no impostor was seen in training either. The scaled
Manhattan baseline is scored under exactly the same strict protocol, plus the
original all-50-impostor protocol as a check that it reproduces 0.096.

    python tools/cmu_benchmark.py --store data/stores/cmu.npz --out runs/cmu_bench
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keystroke.datasets.store import KeystrokeStore  # noqa: E402
from keystroke.eval.metrics import eer  # noqa: E402
from keystroke.splits import save  # noqa: E402
from keystroke.typenet.embedder import TypeNetEmbedder  # noqa: E402
from keystroke.typenet.train import main as train_main  # noqa: E402


def timing_vectors(store: KeystrokeStore) -> np.ndarray:
    """The 31 CMU features (H x11, DD x10, UD x10) per rep, in seconds."""
    L = 11
    p = store.press.reshape(-1, L)
    r = store.release.reshape(-1, L)
    h = r - p
    dd = p[:, 1:] - p[:, :-1]
    ud = p[:, 1:] - r[:, :-1]
    return np.concatenate([h, dd, ud], axis=1) / 1000.0


def per_subject(scores_fn, subjects, rep_idx, impostor_pool):
    """Mean per-subject EER. scores_fn(train_idx, test_idx) -> scores (higher = genuine)."""
    out = {}
    for u in subjects:
        idx = rep_idx[u]
        train, gen = idx[:200], idx[200:400]
        imp = np.concatenate([rep_idx[o][:5] for o in impostor_pool if o != u])
        g = scores_fn(train, gen)
        i = scores_fn(train, imp)
        out[u] = eer(g, i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/stores/cmu.npz")
    ap.add_argument("--out", default="runs/cmu_bench")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-train", nargs="*", default=[],
                    help="extra stores (other datasets) added to every fold's training set")
    ap.add_argument("--train-args", default="", help="extra args passed to keystroke.typenet.train")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = KeystrokeStore.load(a.store)
    users = np.unique(store.user_ids)
    rep_idx = {u: np.flatnonzero(store.user_ids == u) for u in users}  # store order = session, rep
    X = timing_vectors(store)

    def scaled_manhattan(train, test):
        mu = X[train].mean(0)
        mad = np.abs(X[train] - mu).mean(0)
        return -(np.abs(X[test] - mu) / mad).sum(1)

    base_all = per_subject(scaled_manhattan, users, rep_idx, users)
    print(f"scaled Manhattan, original protocol (50 impostors): {np.mean(list(base_all.values())):.4f}")

    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(users)
    folds = np.array_split(perm, a.folds)
    extra_users = []
    for p in a.extra_train:
        extra_users += np.unique(KeystrokeStore.load(p).user_ids).tolist()

    res_emb, res_base, res_fuse = {}, {}, {}
    for f, test_users in enumerate(folds):
        rest = np.setdiff1d(perm, test_users)
        val = rest[:5]
        train = np.setdiff1d(rest, val)
        sp = {"dataset": f"cmu-fold{f}", "seed": a.seed, "train": sorted(train.tolist() + extra_users),
              "val": sorted(val.tolist()), "test": sorted(test_users.tolist())}
        save(sp, out / f"fold{f}_splits.json")
        run = out / f"fold{f}"
        argv = ["--store", a.store, *a.extra_train, "--splits", str(out / f"fold{f}_splits.json"),
                "--out", str(run), "--max-len", "16", "--steps", str(a.steps),
                "--eval-every", str(max(a.steps // 6, 1)), "--seed", str(a.seed + f)] + a.train_args.split()
        train_main(argv)
        E = TypeNetEmbedder.load(run / "best.pt").embed(store)

        def cos(train_i, test_i):
            t = E[train_i].mean(0)
            t /= np.linalg.norm(t)
            return E[test_i] @ t

        e = per_subject(cos, test_users, rep_idx, test_users)
        b = per_subject(scaled_manhattan, test_users, rep_idx, test_users)

        def fused(train_i, test_i):
            # z-normalise each score against the subject's own enrollment scores
            def z(fn):
                s_tr, s = fn(train_i, train_i), fn(train_i, test_i)
                return (s - s_tr.mean()) / (s_tr.std() + 1e-9)
            return z(cos) + z(scaled_manhattan)

        fu = per_subject(fused, test_users, rep_idx, test_users)
        res_emb.update(e), res_base.update(b), res_fuse.update(fu)
        print(f"fold {f}: embedding {np.mean(list(e.values())):.4f}  "
              f"scaled-manhattan {np.mean(list(b.values())):.4f}  fused {np.mean(list(fu.values())):.4f}",
              flush=True)

    summary = {
        "protocol": "CMU DSL-StrongPassword, 200 enroll / 200 genuine / 5 reps per impostor, "
                    "strict = impostors and test subjects unseen by the encoder, mean per-subject EER",
        "scaled_manhattan_original_protocol": float(np.mean(list(base_all.values()))),
        "strict": {"embedding_cosine": float(np.mean(list(res_emb.values()))),
                   "scaled_manhattan": float(np.mean(list(res_base.values()))),
                   "fused": float(np.mean(list(res_fuse.values())))},
        "folds": a.folds, "steps": a.steps, "extra_train": a.extra_train, "train_args": a.train_args,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
