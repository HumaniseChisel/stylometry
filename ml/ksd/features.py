"""Per-keystroke features, computed for a whole store at once (vectorised).

For keystroke i of a session (sorted by press time p, release r):
    hold = r_i - p_i
    dd   = p_i - p_{i-1}        down-down
    ud   = p_i - r_{i-1}        up-down, NEGATIVE on rollover (v1 clamped this to 0)
    uu   = r_i - r_{i-1}        up-up
    du   = r_i - p_{i-1}        down(prev)-up(this), spans both keys
Each interval is given twice: a signed log, sign(x) * log1p(|x| / 50 ms),
which keeps long pauses from dominating, and seconds clipped to [-1, 3].
Two flags mark the first keystroke (no previous key) and an imputed hold
(key-up never seen). The key identity is NOT a feature: models get the
vocabulary id from `KeystrokeStore.code` and embed it.

N_FEATURES = 12.
"""
from __future__ import annotations

import numpy as np

from .store import KeystrokeStore

N_FEATURES = 12
_LOG_SCALE = 50.0
DEFAULT_HOLD_MS = 100.0


def _slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x) / _LOG_SCALE)


def keystroke_features(store: KeystrokeStore, dtype=np.float32) -> np.ndarray:
    p = store.press.astype(np.float64)
    r = store.release.astype(np.float64).copy()
    n = len(p)
    first = np.zeros(n, dtype=bool)
    starts = store.offsets[:-1][np.diff(store.offsets) > 0]
    first[starts] = True

    imputed = ~np.isfinite(r)
    if imputed.any():
        r[imputed] = p[imputed] + DEFAULT_HOLD_MS
    hold = r - p

    pp = np.roll(p, 1)
    rp = np.roll(r, 1)
    dd, ud, uu, du = p - pp, p - rp, r - rp, r - pp
    for a in (dd, ud, uu, du):
        a[first] = 0.0

    iv = np.stack([hold, dd, ud, uu, du], axis=1)
    out = np.empty((n, N_FEATURES), dtype=dtype)
    out[:, 0:5] = _slog(iv)
    out[:, 5:10] = np.clip(iv / 1000.0, -1.0, 3.0)
    out[:, 10] = first
    out[:, 11] = imputed
    return out


def pad_sessions(feats: np.ndarray, codes: np.ndarray, offsets: np.ndarray,
                 idx: np.ndarray, max_len: int, starts: np.ndarray | None = None):
    """Gather sessions `idx` into padded [B, L, F] float, [B, L] codes, [B] lengths.

    `starts` (optional, per session) crops from that keystroke onward, which
    training uses as augmentation; evaluation always starts at 0.
    """
    B, F = len(idx), feats.shape[1]
    X = np.zeros((B, max_len, F), dtype=np.float32)
    K = np.zeros((B, max_len), dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    for j, i in enumerate(idx):
        a, b = int(offsets[i]), int(offsets[i + 1])
        if starts is not None:
            a = min(a + int(starts[j]), b)
        m = min(b - a, max_len)
        if m <= 0:
            continue
        X[j, :m] = feats[a:a + m]
        X[j, 0, 10] = 1.0               # a crop's first key has no predecessor
        if starts is not None and starts[j] > 0:
            X[j, 0, 1:5] = 0.0
            X[j, 0, 6:10] = 0.0
        K[j, :m] = codes[a:a + m]
        lens[j] = m
    return X, K, lens
