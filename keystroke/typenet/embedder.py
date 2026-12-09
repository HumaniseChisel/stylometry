"""Inference API (spec 2): embed(sessions) -> np.ndarray[n, d], L2-normalised.

    from keystroke.typenet.embedder import TypeNetEmbedder
    emb = TypeNetEmbedder.load("runs/x/best.pt")
    E = emb.embed(sessions)          # keystroke.schema.Session list, or a KeystrokeStore
    score = E[0] @ E[1]              # cosine similarity
    template = emb.enroll(enrollment_sessions)   # mean of k embeddings, renormalised

With the eval harness:

    python -m keystroke.eval run --encoder keystroke.typenet.embedder:load_encoder \
        --encoder-arg checkpoint=runs/x/best.pt ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..datasets.store import KeystrokeStore, StoreBuilder, pad_batch, store_features
from ..schema import Session
from .model import ModelConfig, TypeNet


@torch.no_grad()
def embed_indices(model: TypeNet, store: KeystrokeStore, feats: np.ndarray, idx: np.ndarray,
                  max_len: int, batch: int = 1024) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for a in range(0, len(idx), batch):
        X, K, lens = pad_batch(feats, store.code, store.offsets, idx[a:a + batch], max_len)
        out.append(model(torch.from_numpy(X).to(dev), torch.from_numpy(K).to(dev),
                         torch.from_numpy(lens).to(dev)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.cfg.emb_dim), np.float32)


class TypeNetEmbedder:
    """Implements keystroke.interfaces.Embedder (name, dim, embed)."""

    def __init__(self, model: TypeNet, max_len: int, name: str = "typenet"):
        self.model, self.max_len, self.name = model.eval(), max_len, name

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "TypeNetEmbedder":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = TypeNet(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
        return cls(model.to(device), int(ck["max_len"]), name=f"typenet:{Path(path).parent.name}")

    @property
    def dim(self) -> int:
        return self.model.cfg.emb_dim

    def embed(self, sessions: Sequence[Session] | KeystrokeStore) -> np.ndarray:
        if isinstance(sessions, KeystrokeStore):
            store = sessions
        else:
            b = StoreBuilder(min_keys=0)
            for s in sessions:
                b.add_session(s)
            store = b.build()
            if len(store) != len(sessions):
                raise ValueError("could not pack every session")
        E = embed_indices(self.model, store, store_features(store), np.arange(len(store)), self.max_len)
        empty = store.lengths() == 0
        if empty.any():        # no keystrokes: a fixed unit vector, so the output stays finite
            E[empty] = 0.0
            E[empty, 0] = 1.0
        return E

    def enroll(self, sessions) -> np.ndarray:
        t = self.embed(sessions).mean(0)
        return t / (np.linalg.norm(t) + 1e-12)


def load_encoder(checkpoint: str, device: str = "cpu") -> TypeNetEmbedder:
    """Factory for `keystroke.eval.encoder.load_encoder`."""
    return TypeNetEmbedder.load(checkpoint, device=device)


Embedder = TypeNetEmbedder
