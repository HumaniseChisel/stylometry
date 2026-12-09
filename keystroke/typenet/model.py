"""TypeNet-style keystroke embedder (Acien et al., IEEE T-BIOM 2022), with
the fixes the v1 model lacked:

  * key identity is a learned embedding (current and previous key), not a
    scaled character code;
  * padded positions are masked, and the sequence is pooled over all valid
    steps (mean + std statistics) instead of taking the last time step;
  * output is an L2-normalised d-dim vector, so verification is a cosine.

`pool="last"` with `bidirectional=False` reproduces original TypeNet.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..datasets.store import N_STORE_FEATURES
from ..features import VOCAB_SIZE


@dataclass
class ModelConfig:
    n_features: int = N_STORE_FEATURES
    vocab_size: int = VOCAB_SIZE
    key_dim: int = 32
    hidden: int = 128
    layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.2
    emb_dim: int = 128
    pool: str = "stats"        # "stats" | "mean" | "last"

    def to_dict(self):
        return asdict(self)


class TypeNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.key_emb = nn.Embedding(cfg.vocab_size, cfg.key_dim, padding_idx=0)
        in_dim = cfg.n_features + 2 * cfg.key_dim
        self.inp = nn.Sequential(nn.Linear(in_dim, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.GELU())
        self.rnn = nn.LSTM(cfg.hidden, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                           bidirectional=cfg.bidirectional,
                           dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        out = cfg.hidden * (2 if cfg.bidirectional else 1)
        pooled = out * (2 if cfg.pool == "stats" else 1)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(pooled, cfg.emb_dim))

    def forward(self, x: torch.Tensor, keys: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        prev = torch.zeros_like(keys)
        prev[:, 1:] = keys[:, :-1]
        h = torch.cat([x, self.key_emb(keys), self.key_emb(prev)], dim=-1)
        h = self.inp(h)
        lens_c = lens.clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lens_c, batch_first=True, enforce_sorted=False)
        o, _ = self.rnn(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=L)
        mask = (torch.arange(L, device=x.device)[None, :] < lens[:, None]).unsqueeze(-1).float()
        n = mask.sum(1).clamp(min=1.0)
        if self.cfg.pool == "last":
            idx = (lens.clamp(min=1) - 1).view(B, 1, 1).expand(B, 1, o.size(-1))
            z = o.gather(1, idx).squeeze(1)
        else:
            mean = (o * mask).sum(1) / n
            if self.cfg.pool == "stats":
                var = (((o - mean[:, None]) ** 2) * mask).sum(1) / n
                z = torch.cat([mean, (var + 1e-6).sqrt()], dim=-1)
            else:
                z = mean
        return F.normalize(self.head(z), dim=-1)
