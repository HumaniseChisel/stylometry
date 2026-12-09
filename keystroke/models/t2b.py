"""PyTorch Type2Branch-style dual-branch encoder.

Follows the published Type2Branch layout (LSIA, KVC-onGoing winner): key-code embedding
concatenated with timing features, then
  branch 1: temporal attention -> BiGRU -> BN/dropout -> sequence self-attention -> BiGRU -> BN
  branch 2: temporal attention -> 3 x (Conv1d k=6 -> BN -> dropout -> squeeze-excite) -> mean pool
  head:     concat -> Linear(width) -> ReLU -> BN -> dropout -> Linear(out_dim)
Differences from the reference: padding is masked everywhere (the reference pads with zeros and
lets the network see them), sequence self-attention is length-agnostic (multi-head attention with
a key padding mask instead of a weight matrix tied to L=100), more timing features (spec 1).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import N_FEATURES, VOCAB_SIZE


@dataclass
class T2BConfig:
    width: int = 128          # reference: 512
    filters: int = 64         # reference: 1024
    code_dim: int = 16        # reference: 8
    out_dim: int = 128        # reference: 256 (unnormalised)
    dropout: float = 0.3      # reference: 0.5
    n_features: int = N_FEATURES
    vocab: int = VOCAB_SIZE
    attn_heads: int = 4


class TemporalGate(nn.Module):
    """Additive attention score per timestep, used to re-weight the sequence (masked softmax)."""

    def __init__(self, d: int, units: int):
        super().__init__()
        self.proj = nn.Linear(d, units)
        self.v = nn.Linear(units, 1, bias=False)

    def forward(self, x, mask):
        s = self.v(torch.tanh(self.proj(x))).squeeze(-1)
        s = s.masked_fill(~mask, float("-inf"))
        w = torch.softmax(s, dim=1).nan_to_num(0.0)  # [B, L]
        # the reference appends w as an extra channel; we do the same
        return torch.cat([x, w.unsqueeze(-1) * mask.sum(1, keepdim=True).unsqueeze(-1)], dim=-1)


class SE1d(nn.Module):
    def __init__(self, c: int, r: int = 16):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, max(c // r, 4)), nn.Linear(max(c // r, 4), c)

    def forward(self, x, mask):  # x [B, C, L]
        m = mask.unsqueeze(1).float()
        avg = (x * m).sum(-1) / m.sum(-1).clamp(min=1)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(avg)))).unsqueeze(-1)


class MaskedBN(nn.Module):
    """BatchNorm over valid timesteps only."""

    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x, mask):  # x [B, L, C]
        out = torch.zeros_like(x)
        out[mask] = self.bn(x[mask])
        return out


def _run_gru(gru: nn.GRU, x, lengths):
    packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu().clamp(min=1), batch_first=True,
                                               enforce_sorted=False)
    out, h = gru(packed)
    out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
    return out, h


class Type2BranchEncoder(nn.Module):
    def __init__(self, cfg: T2BConfig = T2BConfig()):
        super().__init__()
        self.cfg = cfg
        w, f = cfg.width, cfg.filters
        self.code_emb = nn.Embedding(cfg.vocab, cfg.code_dim, padding_idx=0)
        d_in = cfg.code_dim + cfg.n_features
        self.in_bn = MaskedBN(d_in)
        # branch 1
        self.ta1 = TemporalGate(d_in, w)
        self.gru1 = nn.GRU(d_in + 1, w, batch_first=True, bidirectional=True)
        self.bn1 = MaskedBN(2 * w)
        self.sattn = nn.MultiheadAttention(2 * w, cfg.attn_heads, batch_first=True, dropout=cfg.dropout)
        self.gru2 = nn.GRU(2 * w, w, batch_first=True, bidirectional=True)
        self.bn2 = nn.BatchNorm1d(2 * w)
        # branch 2
        self.ta2 = TemporalGate(d_in, w)
        chans = [d_in + 1, f, 2 * f, 4 * f]
        self.convs = nn.ModuleList(nn.Conv1d(chans[i], chans[i + 1], 6) for i in range(3))
        self.cbns = nn.ModuleList(nn.BatchNorm1d(chans[i + 1]) for i in range(3))
        self.ses = nn.ModuleList(SE1d(chans[i + 1]) for i in range(3))
        # head
        self.fc = nn.Linear(2 * w + 4 * f, w)
        self.fc_bn = nn.BatchNorm1d(w)
        self.out = nn.Linear(w, cfg.out_dim)
        self.drop = nn.Dropout(cfg.dropout)

    @property
    def dim(self) -> int:
        return self.cfg.out_dim

    def forward(self, x, codes, mask):
        """x [B, L, F] float, codes [B, L] long, mask [B, L] bool -> [B, out_dim] (unnormalised)."""
        lengths = mask.sum(1)
        h = torch.cat([self.code_emb(codes), x], dim=-1)
        h = self.in_bn(h, mask)
        # branch 1
        a = self.ta1(h, mask)
        a, _ = _run_gru(self.gru1, a, lengths)
        a = self.drop(self.bn1(a, mask))
        a2, _ = self.sattn(a, a, a, key_padding_mask=~mask, need_weights=False)
        a = a + a2
        _, hn = _run_gru(self.gru2, a, lengths)
        a = torch.cat([hn[0], hn[1]], dim=-1)
        a = self.drop(self.bn2(a))
        # branch 2
        c = self.ta2(h, mask).transpose(1, 2)  # [B, C, L]
        m = mask.unsqueeze(1).float()
        for conv, bn, se in zip(self.convs, self.cbns, self.ses):
            c = self.drop(bn(F.relu(conv(F.pad(c * m, (2, 3))))))
            c = se(c, mask)
        c = (c * m).sum(-1) / m.sum(-1).clamp(min=1)
        c = self.drop(c)
        z = torch.cat([a, c], dim=-1)
        z = self.drop(self.fc_bn(F.relu(self.fc(z))))
        return self.out(z)
