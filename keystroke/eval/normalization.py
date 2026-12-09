"""Score normalisation with an impostor cohort.

The cohort is a set of embeddings from users who are *not* in the test set
(typically train or val users), so normalisation never peeks at test identities.

* ``none``   raw cosine scores.
* ``znorm``  per-template:  (s - mu_T) / sd_T, stats of template vs cohort.
* ``tnorm``  per-probe:     (s - mu_P) / sd_P, stats of probe vs cohort.
* ``snorm``  symmetric:     0.5 * (znorm + tnorm).
* ``asnorm`` adaptive s-norm: like snorm, but each side's stats use only its
  ``top_k`` highest cohort scores (Matejka et al., 2017).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

METHODS = ("none", "znorm", "tnorm", "snorm", "asnorm")

__all__ = ["METHODS", "CohortStats", "cohort_stats", "normalize", "apply_stats"]


@dataclass
class CohortStats:
    mean: np.ndarray
    std: np.ndarray


def cohort_stats(cohort_scores: np.ndarray, top_k: Optional[int] = None) -> CohortStats:
    """Row-wise mean/std of (n_items, n_cohort) scores, optionally of the top-k only."""
    s = np.asarray(cohort_scores, dtype=np.float64)
    if top_k is not None and top_k < s.shape[1]:
        s = -np.partition(-s, top_k - 1, axis=1)[:, :top_k]
    return CohortStats(s.mean(axis=1), np.maximum(s.std(axis=1), 1e-6))


def normalize(
    scores: np.ndarray,
    method: str,
    template_cohort: Optional[np.ndarray] = None,
    probe_cohort: Optional[np.ndarray] = None,
    top_k: int = 200,
) -> np.ndarray:
    """Normalise a (n_probes, n_templates) score matrix.

    ``template_cohort`` is (n_templates, n_cohort): each template scored against
    the cohort. ``probe_cohort`` is (n_probes, n_cohort).
    """
    if method not in METHODS:
        raise ValueError(f"unknown normalisation {method!r}; choose from {METHODS}")
    s = np.asarray(scores, dtype=np.float64)
    if method == "none":
        return s
    k = top_k if method == "asnorm" else None
    z = t = None
    if method in ("znorm", "snorm", "asnorm"):
        if template_cohort is None:
            raise ValueError(f"{method} needs template_cohort scores")
        st = cohort_stats(template_cohort, k)
        z = (s - st.mean[None, :]) / st.std[None, :]
    if method in ("tnorm", "snorm", "asnorm"):
        if probe_cohort is None:
            raise ValueError(f"{method} needs probe_cohort scores")
        sp = cohort_stats(probe_cohort, k)
        t = (s - sp.mean[:, None]) / sp.std[:, None]
    if method == "znorm":
        return z
    if method == "tnorm":
        return t
    return 0.5 * (z + t)


def apply_stats(
    raw: np.ndarray,
    method: str,
    t_mean=None,
    t_std=None,
    p_mean=None,
    p_std=None,
) -> np.ndarray:
    """Normalise raw scores given precomputed template/probe cohort stats.

    Shapes just need to broadcast: use (1, n_templates) / (n_probes, 1) for a
    score matrix, or matching 1-D arrays for a list of (probe, template) pairs.
    """
    if method == "none":
        return raw
    if method == "znorm":
        return (raw - t_mean) / t_std
    if method == "tnorm":
        return (raw - p_mean) / p_std
    if method in ("snorm", "asnorm"):
        return 0.5 * ((raw - t_mean) / t_std + (raw - p_mean) / p_std)
    raise ValueError(f"unknown normalisation {method!r}")
