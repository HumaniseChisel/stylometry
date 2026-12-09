"""Packed storage for many sessions, and vectorised features over it.

Spec 1 JSON is the interchange format; it is far too verbose for 136M
keystrokes. A store keeps paired keystrokes (press, release, code id)
concatenated, with an offsets array, so a whole corpus loads in seconds,
featurises in one vectorised pass and slices without copies.

`store_features` reproduces `keystroke.features.featurize` exactly in its
first 6 channels (checked by tests) and appends 6 extra channels used by the
TypeNet baseline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..features import N_FEATURES as SPEC_FEATURES
from ..features import code_id, pair_keystrokes, signed_log
from ..schema import Session

#: spec channels (hold, dd, ud, uu, du as signed log; hold_missing) + extras
#: (the five intervals in seconds clipped to [-1, 3]; first-keystroke flag)
STORE_FEATURE_NAMES = ("hold", "dd", "ud", "uu", "du", "hold_missing",
                       "hold_s", "dd_s", "ud_s", "uu_s", "du_s", "first")
N_STORE_FEATURES = len(STORE_FEATURE_NAMES)
assert SPEC_FEATURES == 6


@dataclass
class KeystrokeStore:
    press: np.ndarray        # float64 [N] ms
    release: np.ndarray      # float64 [N] ms, NaN when the key-up was never seen
    code: np.ndarray         # int16 [N] ids from keystroke.features.code_id
    offsets: np.ndarray      # int64 [S+1]
    session_ids: np.ndarray  # str [S]
    user_ids: np.ndarray     # str [S]
    device: np.ndarray       # str [S]

    def __len__(self) -> int:
        return len(self.session_ids)

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def subset(self, idx) -> "KeystrokeStore":
        idx = np.asarray(idx, dtype=np.int64)
        lens = self.lengths()[idx]
        if len(idx):
            starts = self.offsets[idx]
            flat = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(lens.sum())
        else:
            flat = np.zeros(0, dtype=np.int64)
        return KeystrokeStore(self.press[flat], self.release[flat], self.code[flat],
                              np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
                              self.session_ids[idx], self.user_ids[idx], self.device[idx])

    def save(self, path: str | Path) -> None:
        np.savez(path, press=self.press, release=self.release, code=self.code,
                 offsets=self.offsets, session_ids=self.session_ids,
                 user_ids=self.user_ids, device=self.device)

    @classmethod
    def load(cls, path: str | Path) -> "KeystrokeStore":
        z = np.load(path, allow_pickle=False)
        return cls(z["press"], z["release"], z["code"], z["offsets"],
                   z["session_ids"], z["user_ids"], z["device"])

    @classmethod
    def concat(cls, stores: Iterable["KeystrokeStore"]) -> "KeystrokeStore":
        stores = list(stores)
        if len(stores) == 1:
            return stores[0]
        offs, base = [np.zeros(1, dtype=np.int64)], 0
        for s in stores:
            offs.append(s.offsets[1:] + base)
            base += s.offsets[-1]
        cat = lambda f: np.concatenate([getattr(s, f) for s in stores])
        return cls(cat("press"), cat("release"), cat("code"), np.concatenate(offs),
                   cat("session_ids"), cat("user_ids"), cat("device"))

    @classmethod
    def from_sessions(cls, sessions: Sequence[Session]) -> "KeystrokeStore":
        b = StoreBuilder(min_keys=0)
        for s in sessions:
            b.add_session(s)
        return b.build()


@dataclass
class StoreBuilder:
    min_keys: int = 1
    _press: list = field(default_factory=list)
    _release: list = field(default_factory=list)
    _code: list = field(default_factory=list)
    _lens: list = field(default_factory=list)
    _sid: list = field(default_factory=list)
    _uid: list = field(default_factory=list)
    _dev: list = field(default_factory=list)

    def add_keystrokes(self, session_id, user_id, press, release, code_ids, device="unknown") -> bool:
        press = np.asarray(press, dtype=np.float64)
        if len(press) < self.min_keys:
            return False
        order = np.argsort(press, kind="stable")
        self._press.append(press[order])
        self._release.append(np.asarray(release, dtype=np.float64)[order])
        self._code.append(np.asarray(code_ids, dtype=np.int16)[order])
        self._lens.append(len(press))
        self._sid.append(str(session_id))
        self._uid.append(str(user_id))
        self._dev.append(device or "unknown")
        return True

    def add_session(self, s: Session) -> bool:
        ks = pair_keystrokes(s)
        return self.add_keystrokes(s.session_id, s.user_id, [k[1] for k in ks], [k[2] for k in ks],
                                   [code_id(k[0]) for k in ks], s.device)

    def build(self) -> KeystrokeStore:
        def cat(xs, dt):
            return np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        return KeystrokeStore(cat(self._press, np.float64), cat(self._release, np.float64),
                              cat(self._code, np.int16),
                              np.concatenate([[0], np.cumsum(self._lens, dtype=np.int64)]).astype(np.int64),
                              np.array(self._sid, dtype=str), np.array(self._uid, dtype=str),
                              np.array(self._dev, dtype=str))


def store_features(store: KeystrokeStore, dtype=np.float32) -> np.ndarray:
    """[N, 12] per-keystroke features for every keystroke in the store.

    Channels 0-5 equal `keystroke.features.featurize(session)["x"]` (spec 1):
    signed log (scale 10 ms) of hold, dd, ud, uu, du, with missing values
    (first key, never-released key) set to 0, plus the hold_missing flag.
    """
    p = store.press.astype(np.float64)
    r = store.release.astype(np.float64)
    n = len(p)
    first = np.zeros(n, dtype=bool)
    lens = store.lengths()
    first[store.offsets[:-1][lens > 0]] = True
    pp, rp = np.roll(p, 1), np.roll(r, 1)
    iv = np.stack([r - p, p - pp, p - rp, r - rp, r - pp], axis=1)
    iv[first, 1:] = np.nan
    missing = ~np.isfinite(r)
    iv = np.where(np.isfinite(iv), iv, np.nan)
    out = np.empty((n, N_STORE_FEATURES), dtype=dtype)
    out[:, 0:5] = signed_log(np.nan_to_num(iv, nan=0.0))
    out[:, 5] = missing
    out[:, 6:11] = np.clip(np.nan_to_num(iv, nan=0.0) / 1000.0, -1.0, 3.0)
    out[:, 11] = first
    return out


def pad_batch(feats: np.ndarray, codes: np.ndarray, offsets: np.ndarray, idx, max_len: int,
              starts=None):
    """Gather sessions `idx` into [B, L, F] float32, [B, L] int64 codes, [B] lengths.

    `starts` crops each session from that keystroke on (training augmentation);
    the crop's first keystroke loses its link to a predecessor, as in spec 1.
    """
    idx = np.asarray(idx)
    B, F = len(idx), feats.shape[1]
    X = np.zeros((B, max_len, F), dtype=np.float32)
    K = np.zeros((B, max_len), dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    for j, i in enumerate(idx):
        a, b = int(offsets[i]), int(offsets[i + 1])
        s = int(starts[j]) if starts is not None else 0
        a = min(a + s, b)
        m = min(b - a, max_len)
        if m <= 0:
            continue
        X[j, :m] = feats[a:a + m]
        K[j, :m] = codes[a:a + m]
        lens[j] = m
        if s > 0:
            X[j, 0, [1, 2, 3, 4, 7, 8, 9, 10]] = 0.0
            X[j, 0, 11] = 1.0
    return X, K, lens
