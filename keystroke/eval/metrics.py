"""Score-level biometric metrics.

Conventions (used everywhere in keystroke.eval):

* Scores are *similarities*: a higher score means "more likely the same person".
* A comparison is accepted at threshold ``t`` when ``score >= t``.
* FMR (= FAR) is the fraction of impostor scores that are accepted.
* FNMR (= FRR) is the fraction of genuine scores that are rejected.

All functions take plain 1-D arrays of genuine and impostor scores and are
fully vectorised, so they scale to tens of millions of comparisons.

The EER uses linear interpolation between the two operating points where the
FMR and FNMR curves cross (the usual "crossing of the DET curve with the
diagonal"). ``FNMR@FMR=x`` is the conservative ISO/IEC 19795-1 definition: the
lowest FNMR among thresholds whose FMR is *at most* x. For the exact numbers the
KVC-onGoing leaderboard uses, see :mod:`keystroke.eval.kvc`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import numpy as np

__all__ = [
    "OperatingCurve",
    "operating_curve",
    "eer",
    "fnmr_at_fmr",
    "fmr_at_fnmr",
    "auc",
    "d_prime",
    "rates_at_threshold",
    "det_points",
    "verification_summary",
    "bootstrap_ci",
]


def _as_1d(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size and not np.all(np.isfinite(a)):
        raise ValueError("scores contain NaN or inf")
    return a


@dataclass
class OperatingCurve:
    """FMR/FNMR at every distinct threshold, thresholds in *descending* order.

    Index 0 is the "accept nothing" point (threshold=+inf, FMR=0, FNMR=1); the
    last index is "accept everything" (FMR=1, FNMR=0).
    """

    thresholds: np.ndarray
    fmr: np.ndarray
    fnmr: np.ndarray
    n_genuine: int
    n_impostor: int


def operating_curve(genuine, impostor) -> OperatingCurve:
    g = _as_1d(genuine)
    i = _as_1d(impostor)
    if g.size == 0 or i.size == 0:
        raise ValueError("need at least one genuine and one impostor score")
    scores = np.concatenate([g, i])
    is_gen = np.concatenate([np.ones(g.size, bool), np.zeros(i.size, bool)])
    order = np.argsort(-scores, kind="mergesort")
    s = scores[order]
    lab = is_gen[order]
    # cumulative counts of accepted genuine/impostor when threshold = s[k]
    cum_g = np.cumsum(lab)
    cum_i = np.cumsum(~lab)
    # keep only the last position of each run of equal scores (threshold t accepts all >= t)
    last = np.r_[s[1:] != s[:-1], True]
    thr = s[last]
    acc_g = cum_g[last]
    acc_i = cum_i[last]
    thr = np.r_[np.inf, thr]
    fmr = np.r_[0.0, acc_i / i.size]
    fnmr = np.r_[1.0, 1.0 - acc_g / g.size]
    return OperatingCurve(thr, fmr, fnmr, int(g.size), int(i.size))


def eer(genuine, impostor, return_threshold: bool = False):
    """Equal error rate (fraction in [0, 1]), linearly interpolated."""
    c = operating_curve(genuine, impostor)
    d = c.fnmr - c.fmr  # starts at +1, ends at -1, non-increasing
    k = int(np.argmax(d <= 0))  # first index where FNMR <= FMR
    if k == 0:  # cannot happen (d[0] == 1) but keep it safe
        val, thr = 0.5 * (c.fmr[0] + c.fnmr[0]), c.thresholds[0]
    else:
        d0, d1 = d[k - 1], d[k]
        a = d0 / (d0 - d1) if d0 != d1 else 0.0
        val = c.fmr[k - 1] + a * (c.fmr[k] - c.fmr[k - 1])
        t0 = c.thresholds[k - 1]
        t1 = c.thresholds[k]
        thr = t1 if not np.isfinite(t0) else t0 + a * (t1 - t0)
    val = float(val)
    return (val, float(thr)) if return_threshold else val


def fnmr_at_fmr(genuine, impostor, target: float, return_threshold: bool = False):
    """Lowest FNMR among thresholds whose FMR <= target (ISO 19795-1 style)."""
    c = operating_curve(genuine, impostor)
    ok = np.nonzero(c.fmr <= target + 1e-15)[0]
    k = int(ok[-1])  # curves are monotone, the last admissible point is the best
    out = float(c.fnmr[k])
    return (out, float(c.thresholds[k])) if return_threshold else out


def fmr_at_fnmr(genuine, impostor, target: float, return_threshold: bool = False):
    """Lowest FMR among thresholds whose FNMR <= target."""
    c = operating_curve(genuine, impostor)
    ok = np.nonzero(c.fnmr <= target + 1e-15)[0]
    k = int(ok[0])
    out = float(c.fmr[k])
    return (out, float(c.thresholds[k])) if return_threshold else out


def auc(genuine, impostor) -> float:
    """ROC AUC = P(genuine > impostor) + 0.5 P(tie) (Mann-Whitney U)."""
    from scipy.stats import rankdata

    g = _as_1d(genuine)
    i = _as_1d(impostor)
    r = rankdata(np.concatenate([g, i]))  # average ranks handle ties
    u = r[: g.size].sum() - g.size * (g.size + 1) / 2.0
    return float(u / (g.size * i.size))


def d_prime(genuine, impostor) -> float:
    g = _as_1d(genuine)
    i = _as_1d(impostor)
    denom = np.sqrt(0.5 * (g.var() + i.var()))
    return float((g.mean() - i.mean()) / denom) if denom > 0 else float("inf")


def rates_at_threshold(genuine, impostor, threshold: float) -> Dict[str, float]:
    g = _as_1d(genuine)
    i = _as_1d(impostor)
    return {
        "fmr": float(np.mean(i >= threshold)),
        "fnmr": float(np.mean(g < threshold)),
    }


def det_points(genuine, impostor, max_points: int = 2000) -> Dict[str, list]:
    """DET curve points (FMR, FNMR), thinned to at most ``max_points``.

    Thinning keeps points evenly spaced in probit space so the low-FMR tail
    survives.
    """
    from scipy.stats import norm

    c = operating_curve(genuine, impostor)
    fmr, fnmr, thr = c.fmr[1:], c.fnmr[1:], c.thresholds[1:]
    if fmr.size > max_points:
        eps = 1e-12
        x = norm.ppf(np.clip(fmr, eps, 1 - eps))
        y = norm.ppf(np.clip(fnmr, eps, 1 - eps))
        arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        targets = np.linspace(0, arc[-1], max_points)
        idx = np.unique(np.searchsorted(arc, targets).clip(0, fmr.size - 1))
        fmr, fnmr, thr = fmr[idx], fnmr[idx], thr[idx]
    return {"fmr": fmr.tolist(), "fnmr": fnmr.tolist(), "threshold": thr.tolist()}


DEFAULT_FMR_TARGETS = (0.001, 0.01, 0.1)


def verification_summary(
    genuine,
    impostor,
    fmr_targets: Sequence[float] = DEFAULT_FMR_TARGETS,
) -> Dict[str, float]:
    """The standard verification table row (all rates as fractions)."""
    g = _as_1d(genuine)
    i = _as_1d(impostor)
    e, t = eer(g, i, return_threshold=True)
    out: Dict[str, float] = {
        "eer": e,
        "eer_threshold": t,
        "auc": auc(g, i),
        "d_prime": d_prime(g, i),
        "n_genuine": int(g.size),
        "n_impostor": int(i.size),
    }
    for x in fmr_targets:
        key = f"fnmr@fmr={x:g}"
        out[key] = fnmr_at_fmr(g, i, x)
        # FMR resolution: with n impostors the smallest non-zero FMR is 1/n.
        out[key + "_resolvable"] = bool(i.size * x >= 10)
    return out


def bootstrap_ci(
    genuine,
    genuine_groups,
    impostor,
    impostor_groups,
    metric: Callable[[np.ndarray, np.ndarray], float] = eer,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Subject-level bootstrap confidence interval for a verification metric.

    ``*_groups`` give the enrolled subject (template owner) of every score.
    Subjects are resampled with replacement and all their scores come along,
    which respects the correlation between scores of the same subject.
    """
    g = _as_1d(genuine)
    i = _as_1d(impostor)
    gg = np.asarray(genuine_groups)
    ig = np.asarray(impostor_groups)
    subjects, g_inv = np.unique(gg, return_inverse=True)
    pos = {s: k for k, s in enumerate(subjects)}
    i_inv = np.array([pos.get(s, -1) for s in ig])
    keep = i_inv >= 0
    i, i_inv = i[keep], i_inv[keep]

    def by_group(inv, n):
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(n + 1))
        return order, bounds

    g_ord, g_b = by_group(g_inv, subjects.size)
    i_ord, i_b = by_group(i_inv, subjects.size)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, subjects.size, subjects.size)
        gi = np.concatenate([g_ord[g_b[p] : g_b[p + 1]] for p in pick])
        ii = np.concatenate([i_ord[i_b[p] : i_b[p + 1]] for p in pick])
        if gi.size == 0 or ii.size == 0:
            continue
        vals.append(metric(g[gi], i[ii]))
    vals = np.asarray(vals)
    return {
        "point": float(metric(g, i)),
        "lo": float(np.quantile(vals, alpha / 2)),
        "hi": float(np.quantile(vals, 1 - alpha / 2)),
        "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
        "n_boot": int(vals.size),
    }
