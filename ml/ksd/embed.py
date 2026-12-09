"""Inference API (spec 2): embed(sessions) -> np.ndarray[n, d], L2-normalised.

    from ksd.embed import Embedder
    emb = Embedder.load("runs/x/best.pt")
    E = emb.embed(sessions)          # list of schema sessions, or a KeystrokeStore
    score = E[0] @ E[1]              # cosine similarity

    template = emb.enroll(enrollment_sessions)   # mean of k embeddings, renormalised
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .features import keystroke_features
from .model import ModelConfig, TypeNet
from .schema import Session
from .store import KeystrokeStore, StoreBuilder
from .train import embed_indices


class Embedder:
    def __init__(self, model: TypeNet, max_len: int):
        self.model, self.max_len = model.eval(), max_len

    @classmethod
    def load(cls, path: str | Path) -> "Embedder":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = TypeNet(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
        return cls(model, int(ck["max_len"]))

    @property
    def dim(self) -> int:
        return self.model.cfg.emb_dim

    def embed(self, sessions: Sequence[Session] | KeystrokeStore) -> np.ndarray:
        if isinstance(sessions, KeystrokeStore):
            store = sessions
        else:
            b = StoreBuilder()
            for s in sessions:
                b.add_session(s)
            store = b.build()
            if len(store) != len(sessions):
                raise ValueError("every session needs at least one keystroke")
        feats = keystroke_features(store)
        return embed_indices(self.model, store, feats, np.arange(len(store)), self.max_len)

    def enroll(self, sessions) -> np.ndarray:
        t = self.embed(sessions).mean(0)
        return t / (np.linalg.norm(t) + 1e-12)


def embed(sessions, checkpoint: str | Path) -> np.ndarray:
    return Embedder.load(checkpoint).embed(sessions)
