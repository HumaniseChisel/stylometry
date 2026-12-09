"""Minimal verification metrics used during training (the full harness lives in keystroke.eval)."""
from __future__ import annotations

import numpy as np


def eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Equal error rate for similarity scores (higher = more likely genuine)."""
    g, i = np.asarray(genuine, float), np.asarray(impostor, float)
    if len(g) == 0 or len(i) == 0:
        return float("nan")
    s = np.concatenate([g, i])
    y = np.concatenate([np.ones_like(g), np.zeros_like(i)])
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    frr = 1 - tp / len(g)          # genuine rejected when threshold just below each score
    far = fp / len(i)
    k = np.argmin(np.abs(frr - far))
    return float((frr[k] + far[k]) / 2)


def kvc_protocol_scores(emb_by_user: dict[str, np.ndarray], k_enroll: int = 5, n_genuine: int = 10,
                        n_impostor_users: int = 20, seed: int = 0):
    """KVC-style: per user, mean of k enrollment embeddings vs n genuine probes and one probe from
    each of n_impostor_users other users. Returns per-user (genuine, impostor) score arrays.
    Embeddings must be L2-normalised; score = cosine."""
    rng = np.random.default_rng(seed)
    users = [u for u, e in emb_by_user.items() if len(e) >= k_enroll + 1]
    out = {}
    for u in users:
        e = emb_by_user[u]
        tmpl = e[:k_enroll].mean(0)
        tmpl /= np.linalg.norm(tmpl) + 1e-12
        gen = e[k_enroll:k_enroll + n_genuine] @ tmpl
        others = [v for v in users if v != u]
        pick = rng.choice(len(others), size=min(n_impostor_users, len(others)), replace=False)
        probes = []
        for j in pick:
            ev = emb_by_user[others[j]]
            probes.append(ev[k_enroll + rng.integers(0, max(1, len(ev) - k_enroll))])
        out[u] = (gen, np.stack(probes) @ tmpl)
    return out


def summarize(per_user) -> dict[str, float]:
    g = np.concatenate([v[0] for v in per_user.values()])
    i = np.concatenate([v[1] for v in per_user.values()])
    per = [eer(a, b) for a, b in per_user.values()]
    return {"eer_global": eer(g, i), "eer_mean_per_user": float(np.nanmean(per)),
            "n_users": len(per_user)}
