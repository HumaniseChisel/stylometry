"""Shared interfaces (spec 2). Keep this file small and stable."""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .schema import Session


@runtime_checkable
class Embedder(Protocol):
    """Maps sessions to L2-normalised embeddings. Must not read ``session.user_id``."""

    name: str
    dim: int

    def embed(self, sessions: Sequence[Session]) -> np.ndarray:  # [n, dim]
        ...


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def cosine_scores(templates: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """[m, d] x [n, d] -> [m, n] cosine similarities (inputs need not be normalised)."""
    return l2_normalize(templates) @ l2_normalize(probes).T
