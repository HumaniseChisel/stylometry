"""Open-set verification and 1:N identification protocol.

Given embeddings of *test* sessions (users never seen in training), every
eligible user gets a fixed set of probe sessions and an enrolment pool of
``max(ks)`` other sessions. For each enrolment size ``k`` the template is built
from the first ``k`` sessions of the pool, so all ``k`` settings are scored on
exactly the same probes and are directly comparable.

Templates:

* ``mean_embedding`` (project spec): mean of the k embeddings, re-normalised;
  score = cosine(probe, template).
* ``mean_score``: score = mean over the k enrolment sessions of
  cosine(probe, enrolment session). This is how KVC-onGoing fuses its five
  enrolment comparisons.

Verification: every probe is compared with its own template (genuine) and with
every other user's template (impostor; uniformly subsampled when there are more
than ``max_impostor_scores``). Identification (closed-set 1:N): each probe is
ranked against all templates; ties are counted against the system
(pessimistic).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import metrics as M
from .normalization import METHODS, apply_stats, cohort_stats

__all__ = ["EvalConfig", "Protocol", "build_protocol", "evaluate_embeddings"]


@dataclass
class EvalConfig:
    ks: Tuple[int, ...] = (1, 5)
    max_probes_per_user: int = 10
    min_probes_per_user: int = 1
    enroll_strategy: str = "first"  # "first" (input order) or "random"
    template: str = "mean_embedding"  # or "mean_score"
    norms: Tuple[str, ...] = ("none",)
    asnorm_top_k: int = 200
    fmr_targets: Tuple[float, ...] = (0.001, 0.01, 0.1)
    ranks: Tuple[int, ...] = (1, 5, 10)
    cmc_max_rank: int = 20
    max_impostor_scores: int = 5_000_000
    per_user_impostors: int = 100
    n_repeats: int = 1
    n_boot: int = 0
    det_points: int = 1000
    chunk: int = 1024
    seed: int = 0
    keep_scores: bool = False  # keep raw genuine/impostor arrays under "_scores" (not JSON-friendly)

    def validate(self):
        if self.template not in ("mean_embedding", "mean_score"):
            raise ValueError("template must be 'mean_embedding' or 'mean_score'")
        if self.enroll_strategy not in ("first", "random"):
            raise ValueError("enroll_strategy must be 'first' or 'random'")
        for n in self.norms:
            if n not in METHODS:
                raise ValueError(f"unknown normalisation {n!r}")
        if not self.ks or min(self.ks) < 1:
            raise ValueError("ks must be positive")


@dataclass
class Protocol:
    users: List[str]
    enroll: List[np.ndarray]  # per user: indices of the enrolment pool (len max_k)
    probes: List[np.ndarray]  # per user: probe indices
    skipped_users: List[str] = field(default_factory=list)


def build_protocol(user_ids: Sequence[str], cfg: EvalConfig, rng: np.random.Generator) -> Protocol:
    """Assign enrolment pools and probes. ``user_ids[i]`` is the owner of session i."""
    max_k = max(cfg.ks)
    by_user: Dict[str, List[int]] = {}
    for i, u in enumerate(map(str, user_ids)):
        by_user.setdefault(u, []).append(i)
    users, enroll, probes, skipped = [], [], [], []
    for u, idx in by_user.items():
        idx = np.asarray(idx)
        if len(idx) < max_k + cfg.min_probes_per_user:
            skipped.append(u)
            continue
        if cfg.enroll_strategy == "random":
            idx = idx[rng.permutation(len(idx))]
        users.append(u)
        enroll.append(idx[:max_k])
        probes.append(idx[max_k : max_k + cfg.max_probes_per_user])
    if len(users) < 2:
        raise ValueError(
            f"need >= 2 users with >= {max_k + cfg.min_probes_per_user} sessions; got {len(users)}"
        )
    return Protocol(users, enroll, probes, skipped)


ScoreFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class _Scorer:
    """Raw scores and cohort stats for one (protocol, k) pair.

    ``score_fn(templates [m, d], probes [n, d]) -> [m, n]`` replaces cosine when
    the model provides its own ``score`` (spec 2)."""

    def __init__(self, E: np.ndarray, proto: Protocol, k: int, template: str, cohort: Optional[np.ndarray],
                 top_k: int, score_fn: Optional[ScoreFn] = None):
        self.E = E
        self.score_fn = score_fn
        self.template = template
        self.k = k
        enr = np.stack([e[:k] for e in proto.enroll])  # (U, k)
        self.En = E[enr]  # (U, k, d)
        if template == "mean_embedding":
            T = self.En.mean(axis=1)
            self.T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        self.cohort = cohort
        self.top_k = top_k
        self._tstats: Dict[bool, Tuple[np.ndarray, np.ndarray]] = {}

    def sim(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """[len(A), len(B)] scores, A = templates side, B = probes side."""
        if self.score_fn is None:
            return A @ B.T
        out = np.asarray(self.score_fn(A, B), dtype=np.float64)
        if out.shape != (len(A), len(B)):
            raise ValueError(f"score() returned shape {out.shape}, expected {(len(A), len(B))}")
        return out

    def raw(self, P: np.ndarray) -> np.ndarray:
        """(n_probes, n_users) raw scores."""
        if self.template == "mean_embedding":
            return self.sim(self.T, P).T
        U, k, d = self.En.shape
        return self.sim(self.En.reshape(U * k, d), P).T.reshape(len(P), U, k).mean(axis=2)

    def raw_pairs(self, P: np.ndarray, users: np.ndarray) -> np.ndarray:
        if self.score_fn is not None:  # group by user: one call per template
            out = np.empty(len(P))
            for u in np.unique(users):
                m = users == u
                if self.template == "mean_embedding":
                    out[m] = self.sim(self.T[u : u + 1], P[m])[0]
                else:
                    out[m] = self.sim(self.En[u], P[m]).mean(axis=0)
            return out
        if self.template == "mean_embedding":
            return np.einsum("nd,nd->n", P, self.T[users])
        return np.einsum("nd,nkd->n", P, self.En[users]) / self.k

    def template_stats(self, adaptive: bool):
        if adaptive not in self._tstats:
            C = self.cohort
            if self.template == "mean_embedding":
                tc = self.sim(self.T, C)
            else:
                U, k, d = self.En.shape
                tc = self.sim(self.En.reshape(U * k, d), C).reshape(U, k, -1).mean(axis=1)
            st = cohort_stats(tc, self.top_k if adaptive else None)
            self._tstats[adaptive] = (st.mean, st.std)
        return self._tstats[adaptive]

    def probe_stats(self, P: np.ndarray, adaptive: bool):
        st = cohort_stats(self.sim(self.cohort, P).T, self.top_k if adaptive else None)
        return st.mean, st.std


def _norm_args(scorer: _Scorer, method: str, P: np.ndarray, matrix: bool, users=None):
    if method == "none":
        return {}
    ad = method == "asnorm"
    out = {}
    if method in ("znorm", "snorm", "asnorm"):
        tm, ts = scorer.template_stats(ad)
        out["t_mean"], out["t_std"] = (tm[None, :], ts[None, :]) if matrix else (tm[users], ts[users])
    if method in ("tnorm", "snorm", "asnorm"):
        pm, ps = scorer.probe_stats(P, ad)
        out["p_mean"], out["p_std"] = (pm[:, None], ps[:, None]) if matrix else (pm, ps)
    return out


def _evaluate_once(E, proto: Protocol, k: int, method: str, scorer: _Scorer, cfg: EvalConfig, rng) -> Dict:
    U = len(proto.users)
    probe_idx = np.concatenate(proto.probes)
    probe_owner = np.concatenate([np.full(len(p), u) for u, p in enumerate(proto.probes)])
    n_p = len(probe_idx)
    total_imp = n_p * (U - 1)
    per_row = None if total_imp <= cfg.max_impostor_scores else max(1, cfg.max_impostor_scores // n_p)

    gen, imp, imp_grp, ranks = [], [], [], []
    for s in range(0, n_p, cfg.chunk):
        sl = slice(s, s + cfg.chunk)
        P = E[probe_idx[sl]]
        own = probe_owner[sl]
        S = apply_stats(scorer.raw(P), method, **_norm_args(scorer, method, P, True))
        rows = np.arange(len(P))
        g = S[rows, own]
        gen.append(g)
        ranks.append((S >= g[:, None]).sum(axis=1))  # pessimistic: ties count against us
        if per_row is None:
            mask = np.ones_like(S, dtype=bool)
            mask[rows, own] = False
            imp.append(S[mask])
            imp_grp.append(np.broadcast_to(np.arange(U)[None, :], S.shape)[mask])
        else:
            cols = rng.integers(0, U - 1, size=(len(P), per_row))
            cols += cols >= own[:, None]
            imp.append(S[rows[:, None], cols].ravel())
            imp_grp.append(cols.ravel())
    gen = np.concatenate(gen)
    imp = np.concatenate(imp)
    imp_grp = np.concatenate(imp_grp)
    ranks = np.concatenate(ranks)

    ver = M.verification_summary(gen, imp, cfg.fmr_targets)
    ver["impostors_subsampled"] = per_row is not None
    out: Dict = {"verification": ver}
    if cfg.keep_scores:
        out["_scores"] = {"genuine": gen, "impostor": imp}
    if cfg.det_points:
        out["det"] = M.det_points(gen, imp, cfg.det_points)
    if cfg.n_boot:
        out["eer_ci"] = M.bootstrap_ci(gen, probe_owner, imp, imp_grp, M.eer, cfg.n_boot, seed=cfg.seed)

    # mean per-user EER: each template vs its own probes and a fixed sample of others' probes
    m = min(cfg.per_user_impostors, n_p - 1)
    per_user = []
    if m > 0:
        starts = np.r_[0, np.cumsum([len(p) for p in proto.probes])]
        for u in range(U):
            gi = slice(starts[u], starts[u + 1])
            others = np.r_[0 : starts[u], starts[u + 1] : n_p]
            pick = rng.choice(others, size=min(m, others.size), replace=False)
            pairs = np.r_[np.arange(n_p)[gi], pick]
            P = E[probe_idx[pairs]]
            uu = np.full(len(pairs), u)
            sc = apply_stats(scorer.raw_pairs(P, uu), method, **_norm_args(scorer, method, P, False, uu))
            ng = starts[u + 1] - starts[u]
            per_user.append(M.eer(sc[:ng], sc[ng:]))
    out["per_user"] = {
        "mean_eer": float(np.mean(per_user)) if per_user else float("nan"),
        "median_eer": float(np.median(per_user)) if per_user else float("nan"),
        "impostors_per_user": int(m),
    }
    ident = {f"rank{r}": float(np.mean(ranks <= r)) for r in cfg.ranks}
    ident["cmc"] = [float(np.mean(ranks <= r)) for r in range(1, min(cfg.cmc_max_rank, U) + 1)]
    ident["gallery_size"] = U
    out["identification"] = ident
    out["counts"] = {"users": U, "probes": int(n_p), "enrolment_sessions_per_user": k}
    return out


def _mean_results(runs: List[Dict]) -> Dict:
    """Average numeric leaves over repeats; add *_std for scalars."""
    if len(runs) == 1:
        return runs[0]

    def merge(vals):
        v0 = vals[0]
        if isinstance(v0, dict):
            out = {}
            for key in v0:
                out[key] = merge([v[key] for v in vals])
                if isinstance(v0[key], float):
                    out[key + "_std"] = float(np.std([v[key] for v in vals], ddof=1))
            return out
        if isinstance(v0, bool) or isinstance(v0, int):
            return v0
        if isinstance(v0, float):
            return float(np.mean(vals))
        if isinstance(v0, list) and v0 and isinstance(v0[0], float) and all(len(v) == len(v0) for v in vals):
            return list(np.mean(np.asarray(vals), axis=0))
        return v0

    out = merge(runs)
    out["n_repeats"] = len(runs)
    return out


def evaluate_embeddings(
    embeddings: np.ndarray,
    user_ids: Sequence[str],
    cfg: Optional[EvalConfig] = None,
    cohort: Optional[np.ndarray] = None,
    score_fn: Optional[ScoreFn] = None,
) -> Dict:
    """Run the open-set protocol on precomputed L2-normalised embeddings.

    ``score_fn(templates, probes) -> [m, n]`` overrides cosine (spec 2's
    optional ``Embedder.score``).

    Returns ``{"config": ..., "results": {"k=1": {"none": {...}, "snorm": {...}}, ...},
    "skipped_users": [...]}``. Rates are fractions in [0, 1].
    """
    cfg = cfg or EvalConfig()
    cfg.validate()
    E = np.asarray(embeddings, dtype=np.float64)
    if len(E) != len(user_ids):
        raise ValueError("embeddings and user_ids differ in length")
    needs_cohort = any(n != "none" for n in cfg.norms)
    if needs_cohort and (cohort is None or len(cohort) < 2):
        raise ValueError("score normalisation needs cohort embeddings from non-test users")
    C = np.asarray(cohort, dtype=np.float64) if cohort is not None else None

    results: Dict[str, Dict[str, Dict]] = {}
    skipped: List[str] = []
    runs: Dict[Tuple[int, str], List[Dict]] = {}
    for r in range(cfg.n_repeats):
        rng = np.random.default_rng(cfg.seed + r)
        proto = build_protocol(user_ids, cfg, rng)
        skipped = proto.skipped_users
        for k in cfg.ks:
            scorer = _Scorer(E, proto, k, cfg.template, C, cfg.asnorm_top_k, score_fn)
            for method in cfg.norms:
                sub_rng = np.random.default_rng([cfg.seed, r, k, METHODS.index(method)])
                runs.setdefault((k, method), []).append(_evaluate_once(E, proto, k, method, scorer, cfg, sub_rng))
    for (k, method), rr in runs.items():
        results.setdefault(f"k={k}", {})[method] = _mean_results(rr)
    return {"config": asdict(cfg), "results": results, "skipped_users": skipped}
