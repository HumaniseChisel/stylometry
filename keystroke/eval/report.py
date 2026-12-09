"""End-to-end runner, plots and a Markdown summary."""

from __future__ import annotations

import csv
import dataclasses
import json
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from . import kvc as KVC
from . import metrics as M
from .data import as_session, group_by_user
from .encoder import Encoder, embed_all, keystroke_table
from .protocol import EvalConfig, evaluate_embeddings

__all__ = ["run_evaluation", "plot_det", "plot_cmc", "write_det_csv", "markdown_summary"]


def _pct(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def markdown_summary(res: Mapping, title: str = "Evaluation") -> str:
    lines = [f"# {title}", ""]
    meta = res.get("meta", {})
    if meta:
        sl = meta.get("keystrokes_per_session", {})
        lines += [
            f"- encoder: `{meta.get('encoder', '?')}` (dim {meta.get('embedding_dim')})",
            f"- test users evaluated: {meta.get('test_users_evaluated')} "
            f"(skipped for too few sessions: {meta.get('test_users_skipped')})",
            f"- keystrokes per test session: median {sl.get('median')}, "
            f"mean {sl.get('mean')}, min {sl.get('min')}, max {sl.get('max')}",
            f"- cohort sessions (non-test users): {meta.get('cohort_sessions', 0)}",
            "",
        ]
    lines += [
        "## Open-set verification and identification",
        "",
        "Rates in %. FNMR@FMR is the lowest FNMR with FMR at most the target. "
        "Rank-k is closed-set identification against all test users (ties count as errors).",
        "",
        "| k | norm | EER | FNMR@FMR=1% | FNMR@FMR=0.1% | AUC | mean per-user EER | Rank-1 | Rank-5 | users | probes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for kname, by_norm in res["protocol"]["results"].items():
        for norm, r in by_norm.items():
            v, i, c = r["verification"], r["identification"], r["counts"]
            f01 = _pct(v["fnmr@fmr=0.001"]) + ("" if v.get("fnmr@fmr=0.001_resolvable", True) else "*")
            lines.append(
                f"| {kname[2:]} | {norm} | {_pct(v['eer'])} | {_pct(v['fnmr@fmr=0.01'])} | {f01} | "
                f"{_pct(v['auc'])} | {_pct(r['per_user']['mean_eer'])} | {_pct(i.get('rank1'))} | "
                f"{_pct(i.get('rank5'))} | {c['users']} | {c['probes']} |"
            )
    lines += ["", "\\* fewer than 10 impostor scores per allowed false match: not statistically resolvable.", ""]

    cal = res.get("calibration")
    if cal:
        lines += [
            "## Thresholds fixed on validation users, applied to test users",
            "",
            "| k | norm | target | val threshold | test FMR | test FNMR |",
            "|---|---|---|---|---|---|",
        ]
        for kname, by_norm in cal.items():
            for norm, rows in by_norm.items():
                for target, r in rows.items():
                    if not r.get("resolvable", True):
                        lines.append(f"| {kname[2:]} | {norm} | {target} | too few val impostors | | |")
                        continue
                    lines.append(
                        f"| {kname[2:]} | {norm} | {target} | {r['threshold']:.4f} | "
                        f"{_pct(r['test_fmr'])} | {_pct(r['test_fnmr'])} |"
                    )
        lines.append("")

    if "kvc" in res:
        lines += [
            "## KVC-onGoing protocol (5 enrolment, 10 genuine, 20 impostor sessions per subject)",
            "",
            "Our data, so this is a reference point, not a leaderboard entry. `mean_score` is KVC's "
            "own fusion (mean of the 5 enrolment comparisons); `mean_embedding` is spec 2's template.",
            "",
            "| template | | EER | FNMR@0.1% | FNMR@1% | FNMR@10% | AUC | Acc | Rank-1 | subjects |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for tmpl, k in res["kvc"].items():
            g, p = k["global"], k["mean_per_subject"]
            lines += [
                f"| {tmpl} | global | {g['eer']:.2f} | {g['fnmr@0.1%fmr']:.2f} | {g['fnmr@1%fmr']:.2f} | "
                f"{g['fnmr@10%fmr']:.2f} | {g['auc']:.2f} | {g['accuracy']:.2f} | | {k['protocol']['subjects']} |",
                f"| {tmpl} | mean per-subject | {p['eer']:.2f} | | | | {p['auc']:.2f} | {p['accuracy']:.2f} | "
                f"{p['rank1']:.2f} | |",
            ]
        lines += [
            "",
            "Published best (LSIA / Type2Branch, KVC evaluation set): desktop global EER 3.33, per-subject "
            "EER 0.77, Rank-1 98.04; mobile global EER 3.61, per-subject EER 1.03, Rank-1 96.11.",
            "",
        ]
        for tmpl, k in res["kvc"].items():
            if "fairness" in k:
                fair = ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in k["fairness"].items())
                lines += [f"Fairness ({tmpl}): {fair}", ""]
    return "\n".join(lines)


def write_det_csv(res: Mapping, path: str) -> str:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "norm", "fmr", "fnmr", "threshold"])
        for kname, by_norm in res["protocol"]["results"].items():
            for nm, r in by_norm.items():
                d = r.get("det")
                if d:
                    for a, b, t in zip(d["fmr"], d["fnmr"], d["threshold"]):
                        w.writerow([kname[2:], nm, a, b, t])
    return path


def plot_det(res: Mapping, path: str, title: str = "DET") -> Optional[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.stats import norm
    except ImportError:
        return None
    ticks = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5]
    tl = norm.ppf(ticks)
    fig, ax = plt.subplots(figsize=(6, 6))
    for kname, by_norm in res["protocol"]["results"].items():
        for nm, r in by_norm.items():
            if "det" not in r:
                continue
            fmr = np.clip(np.asarray(r["det"]["fmr"]), 1e-6, 1 - 1e-6)
            fnmr = np.clip(np.asarray(r["det"]["fnmr"]), 1e-6, 1 - 1e-6)
            ax.plot(norm.ppf(fmr), norm.ppf(fnmr), label=f"{kname} {nm} (EER {100 * r['verification']['eer']:.2f}%)")
    ax.plot([tl[0], tl[-1]], [tl[0], tl[-1]], "k:", lw=0.8)
    ax.set_xticks(tl)
    ax.set_xticklabels([f"{100 * t:g}" for t in ticks])
    ax.set_yticks(tl)
    ax.set_yticklabels([f"{100 * t:g}" for t in ticks])
    ax.set_xlim(tl[0], tl[-1])
    ax.set_ylim(tl[0], tl[-1])
    ax.set_xlabel("FMR / FAR (%)")
    ax.set_ylabel("FNMR / FRR (%)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    return path


def plot_cmc(res: Mapping, path: str, title: str = "CMC") -> Optional[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for kname, by_norm in res["protocol"]["results"].items():
        for nm, r in by_norm.items():
            c = r["identification"]["cmc"]
            ax.plot(range(1, len(c) + 1), 100 * np.asarray(c), marker=".", label=f"{kname} {nm}")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Identification rate (%)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    return path


def _strip_private(obj):
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    return obj


def _calibrate(val_res: Mapping, test_res: Mapping, fmr_targets: Sequence[float]) -> Dict:
    """Pick thresholds on validation scores (EER point, FMR targets) and read
    the error rates they give on the test scores."""
    out: Dict = {}
    for kname, by_norm in test_res["results"].items():
        for nm, r in by_norm.items():
            vs = val_res["results"].get(kname, {}).get(nm, {}).get("_scores")
            ts = r.get("_scores")
            if not vs or not ts:
                continue
            rows = {}
            _, t = M.eer(vs["genuine"], vs["impostor"], return_threshold=True)
            targets = [("EER", t)] + [
                (f"FMR={100 * x:g}%", M.fnmr_at_fmr(vs["genuine"], vs["impostor"], x, return_threshold=True)[1])
                for x in fmr_targets
            ]
            n_vi = len(vs["impostor"])
            for (name, thr), x in zip(targets, [None] + list(fmr_targets)):
                rates = M.rates_at_threshold(ts["genuine"], ts["impostor"], thr)
                rows[name] = {
                    "threshold": float(thr),
                    "test_fmr": rates["fmr"],
                    "test_fnmr": rates["fnmr"],
                    # too few val impostors to place a threshold at this FMR
                    "resolvable": bool(x is None or n_vi * x >= 10),
                }
            out.setdefault(kname, {})[nm] = rows
    return out


def run_evaluation(
    encoder: Encoder,
    sessions: Sequence,
    splits: Mapping[str, Sequence[str]],
    cfg: Optional[EvalConfig] = None,
    out_dir: Optional[str] = None,
    cohort_split: str = "train",
    cohort_max_sessions: int = 2000,
    run_kvc: bool = True,
    user_meta: Optional[Mapping[str, Mapping]] = None,
    encoder_name: str = "",
    batch_size: int = 512,
    seed: int = 0,
    calibrate_on_val: bool = True,
) -> Dict:
    """Embed test (and cohort, val) sessions once, run the open-set protocol,
    calibrate thresholds on val users, run the KVC protocol; write
    results.json, summary.md, det.png, det.csv and cmc.png."""
    cfg = cfg or EvalConfig(seed=seed)
    sessions = [as_session(s) for s in sessions]
    test_users = set(map(str, splits["test"]))
    val_users = set(map(str, splits.get("val", [])))
    test = [s for s in sessions if s.user_id in test_users]
    if not test:
        raise ValueError("no sessions from test users")
    score_fn = getattr(encoder, "score", None)
    t0 = time.time()
    E = embed_all(encoder, test, batch_size)
    t_embed = time.time() - t0
    users = [s.user_id for s in test]

    cohort = None
    needs_cohort = any(n != "none" for n in cfg.norms)
    n_cohort = 0
    if needs_cohort:
        pool_users = set(map(str, splits.get(cohort_split, [])))
        if pool_users & test_users:
            raise ValueError("cohort users overlap test users")
        pool = [s for s in sessions if s.user_id in pool_users]
        if len(pool) > cohort_max_sessions:
            pick = np.random.default_rng(seed).choice(len(pool), cohort_max_sessions, replace=False)
            pool = [pool[i] for i in sorted(pick)]
        if len(pool) < 2:
            raise ValueError(f"score normalisation needs cohort sessions from the {cohort_split!r} split")
        cohort = embed_all(encoder, pool, batch_size)
        n_cohort = len(pool)

    want_cal = calibrate_on_val and len(val_users) >= 2
    cfg = dataclasses.replace(cfg, keep_scores=cfg.keep_scores or want_cal)
    proto = evaluate_embeddings(E, users, cfg, cohort, score_fn)
    res: Dict = {"protocol": proto}

    if want_cal:
        val = [s for s in sessions if s.user_id in val_users]
        try:
            Ev = embed_all(encoder, val, batch_size)
            vres = evaluate_embeddings(Ev, [s.user_id for s in val], cfg, cohort, score_fn)
            res["calibration"] = _calibrate(vres, proto, cfg.fmr_targets)
        except ValueError as err:  # e.g. too few val sessions per user
            res["calibration_error"] = str(err)

    if run_kvc:
        res["kvc"] = {}
        for tmpl in ("mean_score", "mean_embedding"):
            try:
                res["kvc"][tmpl] = KVC.evaluate_kvc(
                    [s.session_id for s in test], users, E, user_meta, seed=seed, template=tmpl
                )
            except ValueError as err:
                res.pop("kvc", None)
                res["kvc_error"] = str(err)
                break

    lengths = np.array([len(keystroke_table(s)) for s in test])
    n_users = len(group_by_user(test))
    res["meta"] = {
        "encoder": encoder_name or getattr(encoder, "name", None) or type(encoder).__name__,
        "test_users": n_users,
        "test_users_evaluated": n_users - len(proto["skipped_users"]),
        "test_users_skipped": len(proto["skipped_users"]),
        "test_sessions": len(test),
        "keystrokes_per_session": {
            "median": float(np.median(lengths)), "mean": round(float(lengths.mean()), 1),
            "min": int(lengths.min()), "max": int(lengths.max()),
        },
        "cohort_split": cohort_split if needs_cohort else None,
        "cohort_sessions": n_cohort,
        "custom_score_fn": score_fn is not None,
        "embed_seconds": round(t_embed, 3),
        "embedding_dim": int(E.shape[1]),
    }
    res = _strip_private(res)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "results.json", "w") as f:
            json.dump(res, f, indent=1, default=float)
        name = res["meta"]["encoder"]
        (out / "summary.md").write_text(markdown_summary(res, f"Evaluation: {name}"))
        write_det_csv(res, str(out / "det.csv"))
        plot_det(res, str(out / "det.png"), f"DET: {name}")
        plot_cmc(res, str(out / "cmc.png"), f"CMC: {name}")
    return res
