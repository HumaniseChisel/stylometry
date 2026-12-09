"""Metric-learning losses over L2-normalised embeddings with user labels.

triplet  - batch-hard triplet with a margin on Euclidean distance (TypeNet
           used random triplets; batch-hard mining is strictly stronger).
supcon   - supervised contrastive loss (Khosla et al. 2020).
amsoftmax- additive-margin softmax over training users (speaker-verification
           standard); needs the number of training users up front.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def batch_hard_triplet(z: torch.Tensor, y: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    d = torch.cdist(z, z)
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    pos = d.masked_fill(~same | eye, -1.0).max(1).values
    neg = d.masked_fill(same, float("inf")).min(1).values
    valid = (pos >= 0) & torch.isfinite(neg)
    return F.relu(pos - neg + margin)[valid].mean() if valid.any() else z.sum() * 0


def supcon(z: torch.Tensor, y: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    sim = z @ z.t() / temperature
    eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    npos = pos.sum(1)
    valid = npos > 0
    loss = -(logp * pos).sum(1)[valid] / npos[valid]
    return loss.mean()


class AMSoftmax(nn.Module):
    def __init__(self, emb_dim: int, n_classes: int, s: float = 30.0, m: float = 0.25):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cos = z @ F.normalize(self.W, dim=-1).t()
        logits = self.s * (cos - self.m * F.one_hot(y, cos.size(1)))
        return F.cross_entropy(logits, y)
