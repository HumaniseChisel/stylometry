"""Minimal verification metrics. The eval package on staging is the reference;
these exist so training can report validation EER without depending on it."""
from __future__ import annotations

import numpy as np


def roc_points(genuine: np.ndarray, impostor: np.ndarray):
    """FAR and FRR at every threshold (higher score = more likely same user)."""
    g = np.asarray(genuine, dtype=np.float64)
    i = np.asarray(impostor, dtype=np.float64)
    s = np.concatenate([g, i])
    y = np.concatenate([np.ones_like(g), np.zeros_like(i)])
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    # keep the last point of each tied score
    keep = np.r_[s[1:] != s[:-1], True]
    tp, fp, thr = tp[keep], fp[keep], s[keep]
    far = np.r_[0.0, fp / max(len(i), 1)]
    frr = np.r_[1.0, 1.0 - tp / max(len(g), 1)]
    return far, frr, np.r_[np.inf, thr]


def eer(genuine, impostor) -> float:
    far, frr, _ = roc_points(genuine, impostor)
    k = np.argmin(np.abs(far - frr))
    # linear interpolation between the crossing points
    d = far - frr
    idx = np.flatnonzero(np.diff(np.sign(d)) != 0)
    if len(idx):
        j = idx[0]
        t = d[j] / (d[j] - d[j + 1]) if d[j] != d[j + 1] else 0.0
        return float(far[j] + t * (far[j + 1] - far[j]))
    return float((far[k] + frr[k]) / 2)


def frr_at_far(genuine, impostor, target: float = 0.01) -> float:
    far, frr, _ = roc_points(genuine, impostor)
    ok = far <= target
    return float(frr[ok].min()) if ok.any() else 1.0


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
