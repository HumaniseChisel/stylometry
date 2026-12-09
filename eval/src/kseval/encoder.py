"""Encoder interface and two reference encoders.

Any object with ``embed(sessions) -> np.ndarray[n, d]`` (L2-normalised rows) can
be evaluated (project spec 2). ``load_encoder("pkg.module:factory")`` imports a
factory/class and calls it with optional keyword arguments.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

__all__ = [
    "Encoder",
    "load_encoder",
    "embed_all",
    "RandomEncoder",
    "HandcraftedEncoder",
    "keystroke_table",
]


@runtime_checkable
class Encoder(Protocol):
    def embed(self, sessions: Sequence[Mapping]) -> np.ndarray:  # pragma: no cover
        ...


def load_encoder(spec: str, **kwargs) -> Encoder:
    """Import ``"package.module:attr"`` and call it (if callable) with kwargs."""
    if ":" not in spec:
        raise ValueError("encoder spec must look like 'package.module:attr'")
    mod_name, attr = spec.split(":", 1)
    obj: Any = importlib.import_module(mod_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if isinstance(obj, type) or (callable(obj) and not hasattr(obj, "embed")):
        obj = obj(**kwargs)
    if not hasattr(obj, "embed"):
        raise TypeError(f"{spec} does not provide an embed(sessions) method")
    return obj


def embed_all(
    encoder: Encoder,
    sessions: Sequence[Mapping],
    batch_size: int = 512,
    renormalize: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """Embed sessions in batches and check the output contract."""
    chunks = []
    for start in range(0, len(sessions), batch_size):
        batch = list(sessions[start : start + batch_size])
        e = np.asarray(encoder.embed(batch))
        if e.ndim != 2 or e.shape[0] != len(batch):
            raise ValueError(f"embed() returned shape {e.shape} for a batch of {len(batch)}")
        chunks.append(e.astype(np.float64))
    emb = np.concatenate(chunks) if chunks else np.zeros((0, 1))
    if not np.all(np.isfinite(emb)):
        raise ValueError("embed() returned NaN or inf")
    norms = np.linalg.norm(emb, axis=1)
    if np.any(np.abs(norms - 1) > 1e-3):
        if not renormalize:
            raise ValueError("embeddings are not L2-normalised")
        warnings.warn("embeddings were not L2-normalised; renormalising", stacklevel=2)
        emb = emb / np.maximum(norms, 1e-12)[:, None]
    return emb.astype(dtype)


class RandomEncoder:
    """Chance-level baseline: a random unit vector per session (deterministic per session_id)."""

    def __init__(self, dim: int = 64, seed: int = 0):
        self.dim = dim
        self.seed = seed

    def embed(self, sessions):
        out = np.empty((len(sessions), self.dim))
        for n, s in enumerate(sessions):
            h = abs(hash((self.seed, str(s["session_id"])))) % (2**32)
            v = np.random.default_rng(h).standard_normal(self.dim)
            out[n] = v / np.linalg.norm(v)
        return out


def keystroke_table(session: Mapping) -> List[Dict]:
    """Pair down/up events into keystrokes ``{key, code, down, up}`` sorted by press time.

    Handles rollover (overlapping keys). A key released without a recorded press
    is dropped; a press with no release gets ``up=None``.
    """
    pending: Dict[str, List[Dict]] = {}
    strokes: List[Dict] = []
    for e in session["events"]:
        ident = e.get("code") or e.get("key") or ""
        if e["type"] == "down":
            if ident in pending and pending[ident] and pending[ident][-1]["up"] is None:
                # auto-repeat: keep the first press only
                continue
            k = {"key": e.get("key", ""), "code": e.get("code", ""), "down": float(e["t"]), "up": None}
            pending.setdefault(ident, []).append(k)
            strokes.append(k)
        else:
            q = pending.get(ident)
            if q:
                for k in q:
                    if k["up"] is None:
                        k["up"] = float(e["t"])
                        break
    strokes.sort(key=lambda k: k["down"])
    return strokes


_DIGRAPHS = (
    "th he in er an re on at en nd ti es or te of ed is it al ar st to nt ng se ha as ou io le "
    "ve co me de hi ri ro ic ne ea ra ce li ch ll be ma si om ur"
).split()


class HandcraftedEncoder:
    """Classical keystroke-dynamics baseline (free text).

    Features: robust statistics (quantiles, mean, std) of log hold time,
    log down-down, log up-down and log up-up latencies, and the median
    down-down latency of 50 frequent English digraphs. Optionally standardised
    with statistics from ``fit(train_sessions)`` (required, so an
    embedding never depends on which batch it was computed in). Rows are L2-normalised.
    """

    _Q = (0.1, 0.25, 0.5, 0.75, 0.9)

    def __init__(self, digraphs: Sequence[str] = _DIGRAPHS):
        self.digraphs = list(digraphs)
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    @staticmethod
    def _stats(x: np.ndarray) -> List[float]:
        if x.size == 0:
            return [np.nan] * 7
        return list(np.quantile(x, HandcraftedEncoder._Q)) + [x.mean(), x.std()]

    def _raw(self, s: Mapping) -> np.ndarray:
        ks = keystroke_table(s)
        down = np.array([k["down"] for k in ks])
        up = np.array([k["up"] if k["up"] is not None else np.nan for k in ks])
        lg = lambda x: np.log1p(np.clip(x[np.isfinite(x)], 0, 5000))
        sg = lambda x: np.sign(x) * np.log1p(np.abs(x))
        hold = lg(up - down)
        dd = lg(np.diff(down))
        ud = down[1:] - up[:-1]
        ud = sg(np.clip(ud[np.isfinite(ud)], -2000, 5000))
        uu = lg(np.diff(up))
        feats = self._stats(hold) + self._stats(dd) + self._stats(ud) + self._stats(uu)
        keys = [str(k["key"]).lower() for k in ks]
        dg: Dict[str, List[float]] = {}
        for a in range(len(ks) - 1):
            dg.setdefault(keys[a] + keys[a + 1], []).append(down[a + 1] - down[a])
        for d in self.digraphs:
            v = np.asarray(dg.get(d, []))
            v = v[(v > 0) & (v < 3000)]
            feats.append(np.log1p(np.median(v)) if v.size else np.nan)
        return np.asarray(feats, dtype=np.float64)

    def features(self, sessions) -> np.ndarray:
        return np.stack([self._raw(s) for s in sessions])

    def fit(self, sessions) -> "HandcraftedEncoder":
        X = self.features(sessions)
        with warnings.catch_warnings():  # digraphs never typed in training stay NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mu = np.nanmean(X, axis=0)
            self.sd = np.nanstd(X, axis=0) + 1e-6
        return self

    def embed(self, sessions) -> np.ndarray:
        if self.mu is None:
            raise RuntimeError("HandcraftedEncoder must be fit() on training sessions first")
        X = self.features(sessions)
        mu, sd = np.nan_to_num(self.mu), np.nan_to_num(self.sd, nan=1.0)
        X = np.where(np.isnan(X), mu, X)
        Z = (X - mu) / sd
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
