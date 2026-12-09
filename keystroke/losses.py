"""Metric-learning losses for batches arranged as K users x N sessions (user-major)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def set2set_loss(emb: torch.Tensor, K: int, N: int, margin: float = 1.5, beta: float = 0.05,
                 symmetric: bool = True) -> torch.Tensor:
    """Type2Branch Set2set loss.

    For every pair of sets (i, j), every genuine pair (a, b) in set i (a < b) and every
    impostor c in set j: hinge(d(a, b) - d(a, c) + margin). Plus a radius-uniformity penalty
    beta * mean_i |r_i / mean(r) - 1| where r_i is set i's mean distance to its centroid.
    The reference uses only i < j; ``symmetric`` also uses i > j.
    """
    e = emb.view(K, N, -1)
    d = torch.cdist(emb, emb).view(K, N, K, N)               # d[i, a, j, c]
    gen = torch.diagonal(d, dim1=0, dim2=2).permute(2, 0, 1)   # [K, N, N]  d(i,a,i,b)
    imp = d                                                    # [K, N, K, N]
    # hinge[i, a, b, j, c] = gen[i,a,b] - imp[i,a,j,c] + margin
    h = F.relu(gen[:, :, :, None, None] - imp[:, :, None, :, :] + margin)
    ab = torch.triu(torch.ones(N, N, dtype=torch.bool, device=emb.device), diagonal=1)
    ij = ~torch.eye(K, dtype=torch.bool, device=emb.device)
    if not symmetric:
        ij = torch.triu(torch.ones(K, K, dtype=torch.bool, device=emb.device), diagonal=1)
    w = ab[None, :, :, None, None] & ij[:, None, None, :, None]
    lsm = (h * w).sum() / (w.sum() * N)
    centroid = e.mean(1, keepdim=True)
    r = (e - centroid).norm(dim=-1).mean(1)                    # [K]
    lrp = (r / r.mean() - 1).abs().mean()
    return lsm + beta * lrp


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al.) on L2-normalised embeddings."""
    z = F.normalize(emb, dim=-1)
    sim = z @ z.T / temperature
    n = z.shape[0]
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp.masked_fill(~pos, 0).sum(1) / pos.sum(1).clamp(min=1)).mean()
