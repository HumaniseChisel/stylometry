"""End-to-end runner, plots and a Markdown summary."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from . import kvc as KVC
from .data import group_by_user
from .encoder import Encoder, embed_all
from .protocol import EvalConfig, evaluate_embeddings

__all__ = ["run_evaluation", "plot_det", "plot_cmc", "markdown_summary"]


def _pct(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def markdown_summary(res: Mapping, title: str = "Evaluation") -> str:
    lines = [f"# {title}", ""]
    meta = res.get("meta", {})
    if meta:
        lines += [
            f"- encoder: `{meta.get('encoder', '?')}`",
            f"- test users evaluated: {meta.get('test_users_evaluated')} "
            f"(skipped for too few sessions: {meta.get('test_users_skipped')})",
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
    if "kvc" in res:
        k = res["kvc"]
        g, p = k["global"], k["mean_per_subject"]
        lines += [
            "## KVC-onGoing protocol (5 enrolment, 10 genuine, 20 impostor sessions per subject)",
            "",
            f"Subjects: {k['protocol']['subjects']}. Our data, so this is a reference point, not a leaderboard entry.",
            "",
            "| | EER | FNMR@0.1% | FNMR@1% | FNMR@10% | AUC | Acc | Rank-1 |",
            "|---|---|---|---|---|---|---|---|",
            f"| global | {g['eer']:.2f} | {g['fnmr@0.1%fmr']:.2f} | {g['fnmr@1%fmr']:.2f} | {g['fnmr@10%fmr']:.2f} | "
            f"{g['auc']:.2f} | {g['accuracy']:.2f} | |",
            f"| mean per-subject | {p['eer']:.2f} | | | | {p['auc']:.2f} | {p['accuracy']:.2f} | {p['rank1']:.2f} |",
            "",
            "Published best (LSIA / Type2Branch, KVC evaluation set): desktop global EER 3.33, per-subject EER 0.77, "
            "Rank-1 98.04; mobile global EER 3.61, per-subject EER 1.03, Rank-1 96.11.",
            "",
        ]
        if "fairness" in k:
            lines += ["Fairness: " + ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in k["fairness"].items()), ""]
    return "\n".join(lines)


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


def run_evaluation(
    encoder: Encoder,
    sessions: Sequence[Mapping],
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
) -> Dict:
    """Embed test (and cohort) sessions once, run the open-set protocol and,
    optionally, the KVC protocol; write results.json, summary.md and plots."""
    cfg = cfg or EvalConfig(seed=seed)
    test_users = set(map(str, splits["test"]))
    test = [s for s in sessions if str(s["user_id"]) in test_users]
    if not test:
        raise ValueError("no sessions from test users")
    t0 = time.time()
    E = embed_all(encoder, test, batch_size)
    t_embed = time.time() - t0
    users = [str(s["user_id"]) for s in test]

    cohort = None
    needs_cohort = any(n != "none" for n in cfg.norms)
    n_cohort = 0
    if needs_cohort:
        pool_users = set(map(str, splits.get(cohort_split, [])))
        if pool_users & test_users:
            raise ValueError("cohort users overlap test users")
        pool = [s for s in sessions if str(s["user_id"]) in pool_users]
        if len(pool) > cohort_max_sessions:
            pick = np.random.default_rng(seed).choice(len(pool), cohort_max_sessions, replace=False)
            pool = [pool[i] for i in sorted(pick)]
        if len(pool) < 2:
            raise ValueError(f"score normalisation needs cohort sessions from the {cohort_split!r} split")
        cohort = embed_all(encoder, pool, batch_size)
        n_cohort = len(pool)

    proto = evaluate_embeddings(E, users, cfg, cohort)
    res: Dict = {"protocol": proto}
    if run_kvc:
        try:
            res["kvc"] = KVC.evaluate_kvc([s["session_id"] for s in test], users, E, user_meta, seed=seed)
        except ValueError as err:
            res["kvc_error"] = str(err)
    n_users = len(group_by_user(test))
    res["meta"] = {
        "encoder": encoder_name or type(encoder).__name__,
        "test_users": n_users,
        "test_users_evaluated": n_users - len(proto["skipped_users"]),
        "test_users_skipped": len(proto["skipped_users"]),
        "test_sessions": len(test),
        "cohort_split": cohort_split if needs_cohort else None,
        "cohort_sessions": n_cohort,
        "embed_seconds": round(t_embed, 3),
        "embedding_dim": int(E.shape[1]),
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "results.json", "w") as f:
            json.dump(res, f, indent=1, default=float)
        (out / "summary.md").write_text(markdown_summary(res, f"Evaluation: {res['meta']['encoder']}"))
        plot_det(res, str(out / "det.png"), f"DET: {res['meta']['encoder']}")
        plot_cmc(res, str(out / "cmc.png"), f"CMC: {res['meta']['encoder']}")
    return res
