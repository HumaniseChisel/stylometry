"""Fast validation during training. The KVC-style protocol here is a light
version of `keystroke.eval.protocol`; the EER itself is the harness's own
`keystroke.eval.metrics.eer`. Final numbers come from `keystroke.typenet.evaluate`,
which runs the full harness."""
from __future__ import annotations

import numpy as np

from ..eval.metrics import eer, fnmr_at_fmr

__all__ = ["eer", "frr_at_far", "verification_scores", "summary", "identification_rank1"]


def frr_at_far(genuine, impostor, target: float = 0.01) -> float:
    return float(fnmr_at_fmr(genuine, impostor, target))


def verification_scores(emb: np.ndarray, users: np.ndarray, k: int = 5,
                        n_verify: int | None = None, n_impostor_users: int | None = None,
                        seed: int = 0):
    """KVC-style scores. Per user: the first k sessions are enrollment
    (template = mean embedding, renormalised); every remaining session of that
    user is a genuine attempt, and sessions of other users are impostor
    attempts against the template. Returns genuine scores, impostor scores and
    per-user EERs.
    """
    rng = np.random.default_rng(seed)
    users = np.asarray(users)
    uniq, inv = np.unique(users, return_inverse=True)
    by_user = [np.flatnonzero(inv == u) for u in range(len(uniq))]
    elig = [u for u in range(len(uniq)) if len(by_user[u]) > k]
    templates, verify = {}, {}
    for u in elig:
        idx = by_user[u]
        t = emb[idx[:k]].mean(0)
        templates[u] = t / (np.linalg.norm(t) + 1e-12)
        v = idx[k:]
        verify[u] = v if n_verify is None else v[:n_verify]
    gen, imp, per_user = [], [], []
    elig_arr = np.array(elig)
    for u in elig:
        g = emb[verify[u]] @ templates[u]
        others = elig_arr[elig_arr != u]
        if n_impostor_users is not None and len(others) > n_impostor_users:
            others = rng.choice(others, n_impostor_users, replace=False)
        imp_idx = np.concatenate([verify[o] for o in others]) if len(others) else np.zeros(0, int)
        i = emb[imp_idx] @ templates[u]
        gen.append(g)
        imp.append(i)
        if len(g) and len(i):
            per_user.append(eer(g, i))
    return (np.concatenate(gen) if gen else np.zeros(0), np.concatenate(imp) if imp else np.zeros(0),
            np.array(per_user))


def summary(emb: np.ndarray, users: np.ndarray, ks=(1, 5), **kw) -> dict:
    out = {}
    for k in ks:
        g, i, pu = verification_scores(emb, users, k=k, **kw)
        if len(g) == 0 or len(i) == 0:
            continue
        out[f"k{k}"] = {"eer_global": eer(g, i), "eer_per_user_mean": float(pu.mean()) if len(pu) else None,
                        "frr_at_far1": frr_at_far(g, i, 0.01), "n_genuine": int(len(g)),
                        "n_impostor": int(len(i)), "n_users": int(len(pu))}
    return out


def identification_rank1(emb: np.ndarray, users: np.ndarray, k: int = 5) -> float | None:
    """1:N closed-set identification among the given users: templates from the
    first k sessions, each remaining session counts as correct when its own
    user's template scores highest."""
    users = np.asarray(users)
    uniq, inv = np.unique(users, return_inverse=True)
    T, probes, labels = [], [], []
    for u in range(len(uniq)):
        idx = np.flatnonzero(inv == u)
        if len(idx) <= k:
            continue
        t = emb[idx[:k]].mean(0)
        T.append(t / (np.linalg.norm(t) + 1e-12))
        probes.append(idx[k:])
        labels.append(np.full(len(idx) - k, len(T) - 1))
    if len(T) < 2:
        return None
    T = np.stack(T)
    P = np.concatenate(probes)
    y = np.concatenate(labels)
    correct = 0
    for a in range(0, len(P), 4096):
        s = emb[P[a:a + 4096]] @ T.T
        correct += int((s.argmax(1) == y[a:a + 4096]).sum())
    return correct / len(P)
