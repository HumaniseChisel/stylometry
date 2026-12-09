"""Train an open-set keystroke encoder with Set2set (or SupCon) loss and a hard-negative curriculum.

python -m keystroke.train --cache data/cache/aalto_desktop.npz --split splits/aalto_desktop.json \
    --out runs/t2b_small --epochs 50
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import UserSessions, load_cache, load_split, split_users
from .losses import set2set_loss, supcon_loss
from .metrics import kvc_protocol_scores, summarize
from .models import build


class CurriculumSampler:
    """Batches of K users x N sessions. After ``delay`` epochs, part of each batch is the nearest
    neighbours (by embedding centroid) of a random anchor user: hard impostors."""

    def __init__(self, users: dict[str, UserSessions], K: int, N: int, L: int, delay: int,
                 max_neighbours: int, crop: bool = True, seed: int = 0):
        self.users, self.ids = users, sorted(users)
        self.K, self.N, self.L = K, N, L
        self.delay, self.max_nb, self.crop = delay, max_neighbours, crop
        self.rng = np.random.default_rng(seed)
        self.neighbours: np.ndarray | None = None
        self.epoch = 0

    def n_neighbours(self) -> int:
        if self.neighbours is None or self.epoch < self.delay:
            return 0
        return min(self.max_nb, (self.epoch - self.delay) // max(1, self.delay) + 1, self.K - 2)

    def set_centroids(self, centroids: np.ndarray) -> None:
        c = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
        k = min(self.max_nb + 1, len(c))
        nb = np.empty((len(c), k - 1), dtype=np.int64)
        for s in range(0, len(c), 2048):
            sim = c[s:s + 2048] @ c.T
            idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
            order = np.take_along_axis(-sim, idx, 1).argsort(1)
            idx = np.take_along_axis(idx, order, 1)
            nb[s:s + 2048] = idx[:, 1:]
        self.neighbours = nb

    def _take(self, us: UserSessions):
        S = len(us)
        pick = self.rng.choice(S, size=self.N, replace=S < self.N)
        x = np.zeros((self.N, self.L, us.x.shape[-1]), np.float32)
        c = np.zeros((self.N, self.L), np.int64)
        m = np.zeros((self.N, self.L), bool)
        for r, p in enumerate(pick):
            n = int(us.mask[p].sum())
            off = int(self.rng.integers(0, n - self.L + 1)) if (self.crop and n > self.L) else 0
            seg = slice(off, off + self.L)
            ln = min(self.L, n - off)
            x[r, :ln], c[r, :ln], m[r, :ln] = us.x[p, seg][:ln], us.codes[p, seg][:ln], True
            if off:  # first keystroke of a crop has no valid predecessor
                x[r, 0, 1:5] = 0.0
        return x, c, m

    def batch(self):
        nn_ = self.n_neighbours()
        if nn_:
            a = int(self.rng.integers(len(self.ids)))
            chosen = [a] + list(self.neighbours[a, :nn_])
            rest = self.rng.choice(len(self.ids), size=self.K * 2, replace=False)
            chosen += [r for r in rest if r not in set(chosen)][: self.K - len(chosen)]
        else:
            chosen = list(self.rng.choice(len(self.ids), size=self.K, replace=False))
        xs, cs, ms = zip(*(self._take(self.users[self.ids[i]]) for i in chosen))
        return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(cs)),
                torch.from_numpy(np.concatenate(ms)))


@torch.no_grad()
def embed_users(model, users: dict[str, UserSessions], L: int, bs: int = 512, normalize: bool = True):
    model.eval()
    out = {}
    for u, us in users.items():
        zs = []
        for s in range(0, len(us), bs):
            m = torch.from_numpy(us.mask[s:s + bs, :L])
            z = model(torch.from_numpy(us.x[s:s + bs, :L]), torch.from_numpy(us.codes[s:s + bs, :L]), m)
            zs.append(z)
        z = torch.cat(zs).numpy()
        if normalize:
            z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
        out[u] = z
    return out


def evaluate(model, users, L, k_enroll=5, seed=0):
    emb = embed_users(model, users, L)
    return summarize(kvc_protocol_scores(emb, k_enroll=k_enroll, seed=seed))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split")
    ap.add_argument("--val-users", type=int, default=200)
    ap.add_argument("--test-users", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--K", type=int, default=40)
    ap.add_argument("--N", type=int, default=15)
    ap.add_argument("--steps", type=int, default=200, help="batches per epoch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--loss", choices=["set2set", "supcon"], default="set2set")
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--curriculum-delay", type=int, default=2)
    ap.add_argument("--max-neighbours", type=int, default=19)
    ap.add_argument("--arch", choices=["t2b", "tfm"], default="t2b")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--out-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    users = load_cache(a.cache)
    split = load_split(a.split) if a.split else split_users(list(users), a.val_users, a.test_users, a.seed)
    tr = {u: users[u] for u in split["train"] if u in users}
    va = {u: users[u] for u in split["val"] if u in users}
    (out / "split.json").write_text(json.dumps(split))
    print(f"users train={len(tr)} val={len(va)} test={len(split['test'])}", flush=True)

    if a.arch == "t2b":
        cfg = dict(width=a.width, filters=a.filters, out_dim=a.out_dim, dropout=a.dropout)
    else:
        cfg = dict(d_model=a.width, layers=a.layers, ff=2 * a.width, out_dim=a.out_dim,
                   dropout=a.dropout, max_len=max(256, a.L))
    model = build(a.arch, **cfg)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    K = min(a.K, len(tr))
    sampler = CurriculumSampler(tr, K, a.N, a.L, a.curriculum_delay, a.max_neighbours, seed=a.seed)
    labels = torch.arange(K).repeat_interleave(a.N)
    best, bad, log = float("inf"), 0, []
    for ep in range(a.epochs):
        sampler.epoch = ep
        if ep >= a.curriculum_delay:
            emb = embed_users(model, tr, a.L)
            sampler.set_centroids(np.stack([emb[u].mean(0) for u in sampler.ids]))
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(a.steps):
            x, c, m = sampler.batch()
            z = model(x, c, m)
            loss = (set2set_loss(z, K, a.N, a.margin, a.beta) if a.loss == "set2set"
                    else supcon_loss(z, labels, a.temperature))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += loss.item()
        res = evaluate(model, va, a.L)
        rec = {"epoch": ep, "loss": tot / a.steps, "neighbours": sampler.n_neighbours(),
               "sec": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in res.items()}}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if res["eer_global"] < best:
            best, bad = res["eer_global"], 0
            torch.save({"arch": a.arch, "cfg": cfg, "state": model.state_dict(), "L": a.L, "args": vars(a)},
                       out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print("best val global EER", best)


if __name__ == "__main__":
    main()
