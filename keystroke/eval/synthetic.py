"""Synthetic data for tests and smoke runs. Not a substitute for real data.

Two generators:

* :func:`synthetic_sessions` writes spec-conformant keystroke sessions. Each
  user has a typing profile (overall speed, hold time, per-key hold offsets,
  per-digraph latency offsets); sessions add session-level drift and
  per-keystroke noise, plus occasional rollover. ``separability`` scales how
  different users' profiles are.
* :func:`synthetic_embeddings` skips keystrokes entirely: unit vectors around a
  per-user centroid, for testing metrics with a known difficulty.
"""

from __future__ import annotations

import string
from typing import Dict, List, Tuple

import numpy as np

from ..schema import Session

__all__ = ["synthetic_sessions", "synthetic_embeddings", "synthetic_user_meta"]

_WORDS = (
    "the of and to in is you that it he was for on are as with his they at be this have from or one had "
    "by word but not what all were we when your can said there use an each which she do how their if will "
    "up other about out many then them these so some her would make like him into time has look two more "
    "write go see number no way could people my than first water been call who oil its now find long down "
    "day did get come made may part over new sound take only little work know place year live me back give "
    "most very after thing our just name good sentence man think say great where help through much before"
).split()
_LETTERS = string.ascii_lowercase + " "


def _code(ch: str) -> str:
    return "Space" if ch == " " else f"Key{ch.upper()}"


def synthetic_sessions(
    n_users: int = 20,
    sessions_per_user: int = 15,
    keys_per_session: int = 60,
    separability: float = 1.0,
    seed: int = 0,
    device: str = "desktop",
    user_prefix: str = "u",
) -> List[Session]:
    rng = np.random.default_rng(seed)
    nl = len(_LETTERS)
    out: List[Dict] = []
    for u in range(n_users):
        uid = f"{user_prefix}{u:04d}"
        base_dd = np.log(170) + separability * 0.25 * rng.standard_normal()
        base_hold = np.log(95) + separability * 0.2 * rng.standard_normal()
        key_hold = separability * 0.15 * rng.standard_normal(nl)
        dig = separability * 0.25 * rng.standard_normal((nl, nl))
        for s in range(sessions_per_user):
            drift_dd = 0.08 * rng.standard_normal()
            drift_hold = 0.05 * rng.standard_normal()
            words: List[str] = []
            while sum(len(w) + 1 for w in words) < keys_per_session:
                words.append(_WORDS[rng.integers(len(_WORDS))])
            text = " ".join(words)[:keys_per_session]
            t = float(rng.uniform(0, 5000))
            events = []
            prev = None
            for ch in text:
                i = _LETTERS.index(ch)
                if prev is not None:
                    t += float(np.exp(base_dd + drift_dd + dig[prev, i] + 0.25 * rng.standard_normal()))
                hold = float(np.exp(base_hold + drift_hold + key_hold[i] + 0.15 * rng.standard_normal()))
                events.append({"type": "down", "code": _code(ch), "key": ch, "t": round(t, 3)})
                events.append({"type": "up", "code": _code(ch), "key": ch, "t": round(t + hold, 3)})
                prev = i
            events.sort(key=lambda e: (e["t"], e["type"] == "down"))
            out.append(Session.from_dict({
                "session_id": f"{uid}-s{s:03d}", "user_id": uid, "device": device,
                "source": "synthetic", "events": events,
            }))
    return out


def synthetic_user_meta(user_ids, seed: int = 0) -> Dict[str, Dict]:
    """Random gender / age-group labels (KVC's six age groups)."""
    rng = np.random.default_rng(seed)
    ages = ["10-13", "14-17", "18-26", "27-35", "36-44", "45-79"]
    return {
        u: {"gender": ["f", "m"][rng.integers(2)], "age_group": ages[rng.integers(len(ages))]}
        for u in user_ids
    }


def synthetic_embeddings(
    n_users: int = 50,
    sessions_per_user: int = 15,
    dim: int = 32,
    noise: float = 0.5,
    seed: int = 0,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """(embeddings, user_ids, session_ids); larger ``noise`` = harder task."""
    rng = np.random.default_rng(seed)
    cent = rng.standard_normal((n_users, dim))
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    X, users, sids = [], [], []
    for u in range(n_users):
        v = cent[u] + noise * rng.standard_normal((sessions_per_user, dim)) / np.sqrt(dim)
        X.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        users += [f"u{u:04d}"] * sessions_per_user
        sids += [f"u{u:04d}-s{s:03d}" for s in range(sessions_per_user)]
    return np.concatenate(X), users, sids
