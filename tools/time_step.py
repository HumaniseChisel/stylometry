"""Time training steps of the TypeNet baseline at Aalto-like scale, to size GPU runs.

    python tools/time_step.py --steps 20 --P 128 --K 4 --max-len 100 --keys 70 [--device cuda]

Builds a synthetic store (timings random, shapes realistic), runs a few
warm-up steps, then times `--steps` full training steps (forward, SupCon
loss, backward, AdamW). Prints seconds per step, sessions per second, the
measured time for one epoch over `--epoch-sessions` sessions, and the
model's analytic FLOPs per session so the time can be scaled to other
hardware. Only the measured lines are measurements; scaling to another
device is an estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keystroke.datasets.store import StoreBuilder, store_features  # noqa: E402
from keystroke.typenet import losses as L  # noqa: E402
from keystroke.typenet.model import ModelConfig, TypeNet  # noqa: E402
from keystroke.typenet.train import Batcher  # noqa: E402


def lstm_flops_per_session(cfg: ModelConfig, T: int) -> float:
    """Forward FLOPs (2 per multiply-add) of input projection + LSTM stack for T steps."""
    d = 2 if cfg.bidirectional else 1
    f = 2 * (cfg.n_features + 2 * cfg.key_dim) * cfg.hidden          # input projection
    inp = cfg.hidden
    for _ in range(cfg.layers):
        f += d * 2 * 4 * (inp + cfg.hidden) * cfg.hidden
        inp = cfg.hidden * d
    return float(f * T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--sessions", type=int, default=15)
    ap.add_argument("--keys", type=int, default=70)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=100)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epoch-sessions", type=int, default=2_500_000,
                    help="sessions in one epoch (Aalto desktop is roughly 168k users x 15)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    rng = np.random.default_rng(0)
    b = StoreBuilder()
    for u in range(a.users):
        for s in range(a.sessions):
            p = np.cumsum(rng.gamma(2.0, 90.0, a.keys))
            b.add_keystrokes(f"u{u}/s{s}", f"u{u}", p, p + rng.gamma(4.0, 25.0, a.keys),
                             rng.integers(2, 60, a.keys))
    store = b.build()
    feats = store_features(store)
    dev = torch.device(a.device)
    cfg = ModelConfig()
    model = TypeNet(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tb = Batcher(store, np.arange(len(store)), feats, a.max_len, a.P, a.K, crop=True)

    def step():
        X, K, lens, y = (t.to(dev) for t in tb.sample())
        loss = L.supcon(model(X, K, lens), y, 0.07)
        opt.zero_grad()
        loss.backward()
        opt.step()

    for _ in range(a.warmup):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(a.steps):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / a.steps
    bs = a.P * a.K
    T = min(a.keys, a.max_len)
    fwd = lstm_flops_per_session(cfg, T)
    out = {
        "device": str(dev), "threads": torch.get_num_threads(), "batch_sessions": bs,
        "keys_per_session": T, "params": sum(p.numel() for p in model.parameters()),
        "measured_sec_per_step": round(sec, 4),
        "measured_sessions_per_sec": round(bs / sec, 1),
        "measured_hours_per_epoch": round(a.epoch_sessions / (bs / sec) / 3600, 2),
        "epoch_sessions": a.epoch_sessions,
        "train_flops_per_session_fwd_bwd": fwd * 3,
        "train_flops_per_epoch": fwd * 3 * a.epoch_sessions,
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
