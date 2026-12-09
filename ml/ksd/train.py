"""Train a keystroke embedder.

    python -m ksd.train --store data/cmu.npz --splits data/cmu_splits.json --out runs/cmu

Batches are P users x K sessions. Validation runs the KVC-style protocol on
the val users (enroll k sessions, verify the rest) and the checkpoint with
the best val EER is kept as best.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import losses as L
from .features import keystroke_features, pad_sessions
from .metrics import summary
from .model import ModelConfig, TypeNet
from .splits import load_splits, split_store
from .store import KeystrokeStore


class Batcher:
    def __init__(self, store: KeystrokeStore, idx: np.ndarray, feats: np.ndarray, max_len: int,
                 P: int, K: int, crop: bool, seed: int = 0):
        self.store, self.feats, self.max_len, self.P, self.K, self.crop = store, feats, max_len, P, K, crop
        self.rng = np.random.default_rng(seed)
        users = store.user_ids[idx]
        uniq, inv = np.unique(users, return_inverse=True)
        self.by_user = [idx[inv == u] for u in range(len(uniq))]
        self.by_user = [s for s in self.by_user if len(s) >= 2]
        self.label_of = {}
        for lab, s in enumerate(self.by_user):
            for i in s:
                self.label_of[int(i)] = lab
        self.n_users = len(self.by_user)

    def sample(self):
        P = min(self.P, self.n_users)
        us = self.rng.choice(self.n_users, P, replace=False)
        idx, y = [], []
        for u in us:
            s = self.by_user[u]
            pick = self.rng.choice(s, self.K, replace=len(s) < self.K)
            idx.extend(pick.tolist())
            y.extend([u] * self.K)
        idx = np.array(idx)
        starts = None
        if self.crop:
            lens = self.store.lengths()[idx]
            slack = np.maximum(lens - self.max_len, 0)
            starts = (self.rng.random(len(idx)) * (slack + 1)).astype(np.int64)
            # sometimes also train on short prefixes so short sessions embed well
            short = self.rng.random(len(idx)) < 0.15
            starts[short] = 0
        X, Kc, lens = pad_sessions(self.feats, self.store.code, self.store.offsets, idx, self.max_len, starts)
        if self.crop:
            short = self.rng.random(len(idx)) < 0.15
            if short.any():
                lens[short] = np.minimum(lens[short], self.rng.integers(10, self.max_len + 1, short.sum()))
        return (torch.from_numpy(X), torch.from_numpy(Kc), torch.from_numpy(lens),
                torch.from_numpy(np.array(y)))


@torch.no_grad()
def embed_indices(model: TypeNet, store: KeystrokeStore, feats: np.ndarray, idx: np.ndarray,
                  max_len: int, batch: int = 1024) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for a in range(0, len(idx), batch):
        X, K, lens = pad_sessions(feats, store.code, store.offsets, idx[a:a + batch], max_len)
        out.append(model(torch.from_numpy(X).to(dev), torch.from_numpy(K).to(dev),
                         torch.from_numpy(lens).to(dev)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.cfg.emb_dim), np.float32)


def evaluate(model, store, feats, idx, max_len, ks=(1, 5), max_users=None, seed=0, **kw) -> dict:
    if max_users is not None:
        users = np.unique(store.user_ids[idx])
        if len(users) > max_users:
            keep = np.random.default_rng(seed).choice(users, max_users, replace=False)
            idx = idx[np.isin(store.user_ids[idx], keep)]
    emb = embed_indices(model, store, feats, idx, max_len)
    return summary(emb, store.user_ids[idx], ks=ks, seed=seed, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=100)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-max-users", type=int, default=1000)
    ap.add_argument("--eval-k", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--loss", choices=["supcon", "triplet", "amsoftmax", "supcon+am"], default="supcon")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--pool", default="stats")
    ap.add_argument("--unidirectional", action="store_true")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    store = KeystrokeStore.concat([KeystrokeStore.load(p) for p in a.store]) if len(a.store) > 1 \
        else KeystrokeStore.load(a.store[0])
    splits = load_splits(a.splits)
    parts = split_store(store, splits)
    feats = keystroke_features(store)
    print({k: (len(v), len(np.unique(store.user_ids[v]))) for k, v in parts.items()}, flush=True)

    cfg = ModelConfig(hidden=a.hidden, layers=a.layers, emb_dim=a.emb_dim, dropout=a.dropout,
                      pool=a.pool, bidirectional=not a.unidirectional)
    model = TypeNet(cfg).to(dev)
    tb = Batcher(store, parts["train"], feats, a.max_len, a.P, a.K, crop=not a.no_crop, seed=a.seed)
    am = L.AMSoftmax(cfg.emb_dim, tb.n_users).to(dev) if "am" in a.loss else None
    params = list(model.parameters()) + (list(am.parameters()) if am else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    warm = max(1, a.steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))

    def loss_fn(z, y):
        if a.loss == "supcon":
            return L.supcon(z, y, a.temperature)
        if a.loss == "triplet":
            return L.batch_hard_triplet(z, y, a.margin)
        if a.loss == "amsoftmax":
            return am(z, y)
        return L.supcon(z, y, a.temperature) + am(z, y)

    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "args": vars(a),
                                                 "max_len": a.max_len}, indent=1))
    log = open(out / "log.jsonl", "a")
    best, t0, run = math.inf, time.time(), []
    for step in range(1, a.steps + 1):
        model.train()
        X, K, lens, y = (t.to(dev) for t in tb.sample())
        z = model(X, K, lens)
        loss = loss_fn(z, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        run.append(loss.item())
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(model, store, feats, parts["val"], a.max_len, ks=a.eval_k,
                           max_users=a.eval_max_users)
            key = f"k{max(a.eval_k)}" if f"k{max(a.eval_k)}" in res else next(iter(res), None)
            score = res[key]["eer_global"] if key else math.inf
            rec = {"step": step, "loss": float(np.mean(run)), "val": res, "sec": round(time.time() - t0, 1)}
            run = []
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            ckpt = {"model": {k: v.cpu() for k, v in model.state_dict().items()}, "config": cfg.to_dict(), "max_len": a.max_len, "step": step}
            torch.save(ckpt, out / "last.pt")
            if score < best:
                best = score
                torch.save(ckpt, out / "best.pt")
    print(f"best val EER ({key}) {best:.4f}")


if __name__ == "__main__":
    main()
