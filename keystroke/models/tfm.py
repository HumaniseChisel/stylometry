"""Transformer keystroke encoder (pre-norm, learned positions, digraph-aware input).

Input token i = code_emb(code_i) + code_emb_prev(code_{i-1}) + MLP(timing_i). Masked attention
pooling + mean pooling -> projection. Faster than the GRU branch on CPU and scales on GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import N_FEATURES, VOCAB_SIZE


@dataclass
class TfmConfig:
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    ff: int = 256
    out_dim: int = 128
    dropout: float = 0.1
    max_len: int = 256
    n_features: int = N_FEATURES
    vocab: int = VOCAB_SIZE


class TransformerEncoder(nn.Module):
    def __init__(self, cfg: TfmConfig = TfmConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.code = nn.Embedding(cfg.vocab, d, padding_idx=0)
        self.prev = nn.Embedding(cfg.vocab, d, padding_idx=0)
        self.time = nn.Sequential(nn.Linear(cfg.n_features, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(cfg.max_len, d)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ff, cfg.dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.attn = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, cfg.out_dim))

    @property
    def dim(self) -> int:
        return self.cfg.out_dim

    def forward(self, x, codes, mask):
        B, L = codes.shape
        prev = F.pad(codes[:, :-1], (1, 0))
        pos = torch.arange(L, device=codes.device).clamp(max=self.cfg.max_len - 1)
        h = self.code(codes) + self.prev(prev) + self.time(x) + self.pos(pos)[None]
        h = self.norm(self.enc(h, src_key_padding_mask=~mask))
        s = self.attn(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = torch.softmax(s, 1).nan_to_num(0).unsqueeze(-1)
        m = mask.unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(torch.cat([(h * w).sum(1), mean], -1))
