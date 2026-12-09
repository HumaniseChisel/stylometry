"""Spec 2 Embedder backed by a trained checkpoint."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from .features import batch_featurize
from .interfaces import l2_normalize
from .models.t2b import T2BConfig, Type2BranchEncoder
from .schema import Session


class TorchEmbedder:
    def __init__(self, ckpt_path: str, crops: int = 1):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = Type2BranchEncoder(T2BConfig(**ck["cfg"]))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.L = ck["L"]
        self.dim = self.model.dim
        self.name = f"t2b:{ckpt_path}"

    @torch.no_grad()
    def embed(self, sessions: Sequence[Session]) -> np.ndarray:
        f = batch_featurize(sessions, self.L)
        z = self.model(torch.from_numpy(f["x"]), torch.from_numpy(f["codes"]), torch.from_numpy(f["mask"]))
        return l2_normalize(z.numpy())
