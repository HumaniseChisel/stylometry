"""Command line: ``python -m kseval <command>``.

    run        evaluate an encoder on sessions + a splits file
    synth      write a synthetic dataset and splits file (smoke tests)
    splits     make a deterministic user-disjoint splits file
    kvc-score  score a KVC comparisons file with an encoder (writes predictions)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _parse_kwargs(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _cmd_run(a):
    from .data import load_sessions, load_splits
    from .encoder import HandcraftedEncoder, load_encoder
    from .protocol import EvalConfig
    from .report import markdown_summary, run_evaluation

    sessions = load_sessions(a.data)
    splits = load_splits(a.splits)
    if a.encoder == "handcrafted":
        enc = HandcraftedEncoder().fit([s for s in sessions if str(s["user_id"]) in set(splits["train"])])
    elif a.encoder == "random":
        from .encoder import RandomEncoder

        enc = RandomEncoder()
    else:
        enc = load_encoder(a.encoder, **_parse_kwargs(a.encoder_arg))
    meta = json.load(open(a.user_meta)) if a.user_meta else None
    cfg = EvalConfig(
        ks=tuple(a.k),
        norms=tuple(a.norm),
        template=a.template,
        enroll_strategy=a.enroll,
        max_probes_per_user=a.max_probes,
        n_repeats=a.repeats,
        n_boot=a.bootstrap,
        max_impostor_scores=a.max_impostors,
        seed=a.seed,
    )
    devices = sorted({s.get("device") for s in sessions if s.get("device")}) if a.by_device else [None]
    for dev in devices:
        subset = sessions if dev is None else [s for s in sessions if s.get("device") == dev]
        out = Path(a.out) / dev if dev else Path(a.out)
        res = run_evaluation(enc, subset, splits, cfg, str(out), a.cohort_split, a.cohort_max,
                             not a.no_kvc, meta, a.encoder, seed=a.seed)
        print(markdown_summary(res, f"Evaluation: {a.encoder}" + (f" ({dev})" if dev else "")))
        print(f"\nwrote {out}/results.json, summary.md, det.png, cmc.png")
    return 0


def _cmd_synth(a):
    from .data import make_splits, save_splits
    from .synthetic import synthetic_sessions

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ss = synthetic_sessions(a.users, a.sessions, a.keys, a.separability, a.seed)
    with open(out / "sessions.jsonl", "w") as f:
        for s in ss:
            f.write(json.dumps(s) + "\n")
    save_splits(make_splits({s["user_id"] for s in ss}, seed=a.seed), out / "splits.json",
                source="kseval synthetic", seed=a.seed)
    print(f"wrote {len(ss)} sessions to {out}/sessions.jsonl and {out}/splits.json")
    return 0


def _cmd_splits(a):
    from .data import load_sessions, make_splits, save_splits

    users = {s["user_id"] for s in load_sessions(a.data, validate=False)}
    sp = make_splits(users, a.val, a.test, a.seed)
    save_splits(sp, a.out, seed=a.seed, val_frac=a.val, test_frac=a.test)
    print({k: len(v) for k, v in sp.items()})
    return 0


def _cmd_kvc_score(a):
    from . import kvc
    from .data import load_sessions
    from .encoder import embed_all, load_encoder

    comps = kvc.read_comparisons(a.comparisons)
    sessions = load_sessions(a.data)
    idx = {str(s["session_id"]): n for n, s in enumerate(sessions)}
    enc = load_encoder(a.encoder, **_parse_kwargs(a.encoder_arg))
    E = embed_all(enc, sessions)
    i = np.array([idx[x] for x, _ in comps])
    j = np.array([idx[y] for _, y in comps])
    cos = np.einsum("nd,nd->n", E[i], E[j])
    kvc.write_predictions((cos + 1) / 2, a.out)
    print(f"wrote {len(comps)} scores to {a.out}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="kseval")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="evaluate an encoder")
    r.add_argument("--data", nargs="+", required=True, help="session JSON/JSONL files or directories")
    r.add_argument("--splits", required=True)
    r.add_argument("--encoder", required=True, help="'package.module:attr', 'handcrafted' or 'random'")
    r.add_argument("--encoder-arg", action="append", help="key=value passed to the encoder factory")
    r.add_argument("--out", default="results")
    r.add_argument("--k", type=int, nargs="+", default=[1, 5])
    r.add_argument("--norm", nargs="+", default=["none", "znorm", "snorm", "asnorm"])
    r.add_argument("--template", default="mean_embedding", choices=["mean_embedding", "mean_score"])
    r.add_argument("--enroll", default="first", choices=["first", "random"])
    r.add_argument("--max-probes", type=int, default=10)
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--bootstrap", type=int, default=0, help="subject-level bootstrap resamples for the EER CI")
    r.add_argument("--max-impostors", type=int, default=5_000_000)
    r.add_argument("--cohort-split", default="train")
    r.add_argument("--cohort-max", type=int, default=2000)
    r.add_argument("--user-meta", help="JSON {user_id: {gender, age_group}} for KVC fairness")
    r.add_argument("--no-kvc", action="store_true")
    r.add_argument("--by-device", action="store_true", help="evaluate each device separately")
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(fn=_cmd_run)

    s = sub.add_parser("synth", help="write a synthetic dataset")
    s.add_argument("--out", default="synthetic")
    s.add_argument("--users", type=int, default=60)
    s.add_argument("--sessions", type=int, default=16)
    s.add_argument("--keys", type=int, default=80)
    s.add_argument("--separability", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_synth)

    sp = sub.add_parser("splits", help="make a user-disjoint splits file")
    sp.add_argument("--data", nargs="+", required=True)
    sp.add_argument("--out", default="splits.json")
    sp.add_argument("--val", type=float, default=0.1)
    sp.add_argument("--test", type=float, default=0.2)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=_cmd_splits)

    k = sub.add_parser("kvc-score", help="score a KVC comparisons file")
    k.add_argument("--comparisons", required=True)
    k.add_argument("--data", nargs="+", required=True, help="KVC test sessions converted to the session spec")
    k.add_argument("--encoder", required=True)
    k.add_argument("--encoder-arg", action="append")
    k.add_argument("--out", default="desktop_predictions.txt")
    k.set_defaults(fn=_cmd_kvc_score)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
