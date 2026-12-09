"""Packed storage for many sessions: one .npz per dataset.

The JSON schema is the interchange format; it is far too verbose for 136M
keystrokes. A store keeps paired keystrokes concatenated with an offsets
array, which loads in seconds and slices without copies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .schema import Keystrokes, Session, pair_events


@dataclass
class KeystrokeStore:
    press: np.ndarray      # float64 [N]
    release: np.ndarray    # float64 [N]
    code: np.ndarray       # int16/int32 [N]
    offsets: np.ndarray    # int64 [S+1]
    session_ids: np.ndarray  # str [S]
    user_ids: np.ndarray     # str [S]
    device: np.ndarray       # str [S]

    def __len__(self) -> int:
        return len(self.session_ids)

    def session(self, i: int) -> Keystrokes:
        a, b = self.offsets[i], self.offsets[i + 1]
        return Keystrokes(self.press[a:b], self.release[a:b], self.code[a:b].astype(np.int32))

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def users(self) -> np.ndarray:
        return np.unique(self.user_ids)

    def subset(self, idx: np.ndarray) -> "KeystrokeStore":
        idx = np.asarray(idx)
        segs = [np.arange(self.offsets[i], self.offsets[i + 1]) for i in idx]
        flat = np.concatenate(segs) if segs else np.zeros(0, dtype=np.int64)
        lens = np.array([len(s) for s in segs], dtype=np.int64)
        return KeystrokeStore(self.press[flat], self.release[flat], self.code[flat],
                              np.concatenate([[0], np.cumsum(lens)]),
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
        offs, base = [np.zeros(1, dtype=np.int64)], 0
        for s in stores:
            offs.append(s.offsets[1:] + base)
            base += s.offsets[-1]
        return cls(np.concatenate([s.press for s in stores]),
                   np.concatenate([s.release for s in stores]),
                   np.concatenate([s.code for s in stores]),
                   np.concatenate(offs),
                   np.concatenate([s.session_ids for s in stores]),
                   np.concatenate([s.user_ids for s in stores]),
                   np.concatenate([s.device for s in stores]))


@dataclass
class StoreBuilder:
    _press: list = field(default_factory=list)
    _release: list = field(default_factory=list)
    _code: list = field(default_factory=list)
    _lens: list = field(default_factory=list)
    _sid: list = field(default_factory=list)
    _uid: list = field(default_factory=list)
    _dev: list = field(default_factory=list)
    min_keys: int = 1

    def add_keystrokes(self, session_id: str, user_id: str, press, release, code_ids,
                       device: str = "") -> bool:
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
        self._dev.append(device or "")
        return True

    def add_session(self, s: Session) -> bool:
        k = pair_events(s["events"])
        return self.add_keystrokes(s["session_id"], s["user_id"], k.press, k.release,
                                   k.code, s.get("device", ""))

    def build(self) -> KeystrokeStore:
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        return KeystrokeStore(cat(self._press, np.float64), cat(self._release, np.float64),
                              cat(self._code, np.int16),
                              np.concatenate([[0], np.cumsum(self._lens, dtype=np.int64)]),
                              np.array(self._sid), np.array(self._uid), np.array(self._dev))
