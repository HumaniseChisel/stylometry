"""KVC-onGoing (Keystroke Verification Challenge, Stragapede et al. 2023/2025).

Public data from the challenge's CodaLab page (registration required), per
scenario ("desktop" | "mobile"):
    <scenario>_dev_set.npy        dict user -> dict session -> float[N, 3]
    <scenario>_test_sessions.npy  dict session -> float[N, 3]
    <scenario>_comparisons.txt    one line: a Python list of (session_a, session_b)
Columns are (press ms, release ms, keycode) and come from the Aalto datasets.

Leakage warning: KVC subjects ARE Aalto participants. A model meant for the
KVC leaderboard must be trained on the KVC dev set only, never on raw Aalto
data, or its evaluation subjects may be in training. Test sessions keep their
raw ids because the comparisons file refers to them.

`write_submission` scores the official comparisons with cosine similarity
of embeddings and writes `<scenario>_predictions.txt` for CodaLab.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from ..keys import code_id, keycode_to_code
from ..schema import Session, events_from_triples, make_session
from ..store import KeystrokeStore, StoreBuilder


def _load(path) -> dict:
    return np.load(path, allow_pickle=True).item()  # official format is a pickled dict


def _split(arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.float64)
    codes = [keycode_to_code(int(k)) for k in arr[:, 2]]
    return arr[:, 0], arr[:, 1], codes


def iter_sessions(data_dir: str | Path, scenario: str = "desktop",
                  part: str = "dev") -> Iterator[Session]:
    data_dir = Path(data_dir)
    if part == "dev":
        d = _load(data_dir / f"{scenario}_dev_set.npy")
        for u, sessions in d.items():
            for s, arr in sessions.items():
                p, r, c = _split(arr)
                yield make_session(f"kvc-{scenario}:{u}/{s}", f"kvc-{scenario}:{u}",
                                   events_from_triples(p, r, c), device=scenario, dataset="kvc")
    else:
        d = _load(data_dir / f"{scenario}_test_sessions.npy")
        for s, arr in d.items():
            p, r, c = _split(arr)
            yield make_session(str(s), "unknown",
                               events_from_triples(p, r, c), device=scenario, dataset="kvc")


def to_store(data_dir: str | Path, scenario: str = "desktop", part: str = "dev") -> KeystrokeStore:
    data_dir = Path(data_dir)
    b = StoreBuilder()
    def add(sid, uid, arr):
        arr = np.asarray(arr, dtype=np.float64)
        ids = [code_id(keycode_to_code(int(k))) for k in arr[:, 2]]
        b.add_keystrokes(sid, uid, arr[:, 0], arr[:, 1], ids, scenario)
    if part == "dev":
        for u, sessions in _load(data_dir / f"{scenario}_dev_set.npy").items():
            for s, arr in sessions.items():
                add(f"kvc-{scenario}:{u}/{s}", f"kvc-{scenario}:{u}", arr)
    else:
        for s, arr in _load(data_dir / f"{scenario}_test_sessions.npy").items():
            add(str(s), "unknown", arr)
    return b.build()


def read_comparisons(data_dir: str | Path, scenario: str) -> list:
    text = (Path(data_dir) / f"{scenario}_comparisons.txt").read_text().strip()
    return ast.literal_eval(text)


def write_submission(store: KeystrokeStore, embed_fn: Callable[[KeystrokeStore], np.ndarray],
                     comparisons: list, out_path: str | Path) -> None:
    """Score each comparison; a side may be one session id or a list (enrollment set)."""
    emb = embed_fn(store)
    index = {sid: i for i, sid in enumerate(store.session_ids)}
    def vec(side):
        ids = side if isinstance(side, (list, tuple)) else [side]
        v = emb[[index[str(i)] for i in ids]].mean(0)
        return v / (np.linalg.norm(v) + 1e-12)
    scores = [float((vec(a) @ vec(b) + 1.0) / 2.0) for a, b in comparisons]
    Path(out_path).write_text(str(scores))
