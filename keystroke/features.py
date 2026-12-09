"""Spec 1 offline features: raw events -> per-keystroke timing features + key-code ids.

pair_keystrokes(session) -> list of (code, down_t, up_t or nan), ordered by down time
featurize(session, max_len) -> dict(codes[int64, L], x[float32, L, F], mask[bool, L])

Timing features per keystroke i (ms, before transform):
  hold = up_i - down_i
  dd   = down_i - down_{i-1}
  ud   = down_i - up_{i-1}          (negative when keys overlap; never clamped)
  uu   = up_i - up_{i-1}
  du   = up_i - down_{i-1}
Transform: signed log, x -> sign(x) * log1p(|x| / 10). Missing values -> 0 with a flag channel.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .schema import Session

# Fixed code vocabulary: index 0 = padding, 1 = unknown. Covers US-layout KeyboardEvent.code values.
_CODES = (
    [f"Key{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    + [f"Digit{d}" for d in range(10)]
    + [f"Numpad{d}" for d in range(10)]
    + ["Space", "Enter", "Backspace", "Tab", "Escape", "CapsLock", "Delete",
       "ShiftLeft", "ShiftRight", "ControlLeft", "ControlRight", "AltLeft", "AltRight",
       "MetaLeft", "MetaRight", "Period", "Comma", "Minus", "Equal", "Quote", "Semicolon",
       "Slash", "Backslash", "BracketLeft", "BracketRight", "Backquote", "IntlBackslash",
       "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown",
       "Insert", "NumpadAdd", "NumpadSubtract", "NumpadMultiply", "NumpadDivide",
       "NumpadDecimal", "NumpadEnter", "NumLock", "ContextMenu", "Fn"]
)
CODE_VOCAB: dict[str, int] = {c: i + 2 for i, c in enumerate(_CODES)}
PAD_ID, UNK_ID = 0, 1
VOCAB_SIZE = len(CODE_VOCAB) + 2
FEATURE_NAMES = ("hold", "dd", "ud", "uu", "du", "hold_missing")
N_FEATURES = len(FEATURE_NAMES)
TIME_SCALE_MS = 10.0


def code_id(code: str) -> int:
    return CODE_VOCAB.get(code, UNK_ID)


def pair_keystrokes(session: Session) -> list[tuple[str, float, float]]:
    """Match each down with the next up of the same code. Drops orphan ups and repeat downs."""
    open_: dict[str, int] = {}
    out: list[list] = []
    for e in session.events:
        if e.type == "down":
            if e.repeat or e.code in open_:  # auto-repeat (flagged or implicit)
                continue
            open_[e.code] = len(out)
            out.append([e.code, e.t, math.nan])
        elif e.type == "up":
            idx = open_.pop(e.code, None)
            if idx is not None:
                out[idx][2] = e.t
    out.sort(key=lambda k: k[1])
    return [tuple(k) for k in out]  # type: ignore[misc]


def signed_log(x: np.ndarray, scale: float = TIME_SCALE_MS) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x) / scale)


def timing_matrix(keys: Sequence[tuple[str, float, float]]) -> np.ndarray:
    """[n, 6] raw-ms features (before transform); missing -> nan except the flag column."""
    n = len(keys)
    down = np.array([k[1] for k in keys], dtype=np.float64)
    up = np.array([k[2] for k in keys], dtype=np.float64)
    f = np.full((n, N_FEATURES), np.nan)
    f[:, 0] = up - down
    if n > 1:
        f[1:, 1] = down[1:] - down[:-1]
        f[1:, 2] = down[1:] - up[:-1]
        f[1:, 3] = up[1:] - up[:-1]
        f[1:, 4] = up[1:] - down[:-1]
    f[:, 5] = np.isnan(up).astype(np.float64)
    return f


def featurize(session: Session, max_len: int | None = None, start: int = 0) -> dict[str, np.ndarray]:
    keys = pair_keystrokes(session)[start:]
    if max_len is not None:
        keys = keys[:max_len]
    raw = timing_matrix(keys)
    x = raw.copy()
    x[:, :5] = signed_log(np.nan_to_num(raw[:, :5], nan=0.0))
    codes = np.array([code_id(k[0]) for k in keys], dtype=np.int64)
    L = max_len if max_len is not None else len(keys)
    out_x = np.zeros((L, N_FEATURES), dtype=np.float32)
    out_c = np.zeros((L,), dtype=np.int64)
    mask = np.zeros((L,), dtype=bool)
    n = min(len(keys), L)
    out_x[:n], out_c[:n], mask[:n] = x[:n], codes[:n], True
    return {"x": out_x, "codes": out_c, "mask": mask}


def batch_featurize(sessions: Sequence[Session], max_len: int) -> dict[str, np.ndarray]:
    feats = [featurize(s, max_len) for s in sessions]
    return {k: np.stack([f[k] for f in feats]) for k in ("x", "codes", "mask")}
