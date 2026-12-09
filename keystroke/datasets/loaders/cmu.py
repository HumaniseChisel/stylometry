"""CMU Keystroke Dynamics Benchmark (Killourhy & Maxion, DSN 2009).

51 subjects type ".tie5Roanl" + Return 400 times over 8 capture sessions. The
CSV ships derived timings in seconds (H = hold, DD = down-down), from which
raw events are rebuilt exactly: down_0 = 0, down_i = down_{i-1} + DD_i,
up_i = down_i + H_i. One repetition = one spec-1 session (11 keystrokes).
The capital R is typed with Shift, but the data has no Shift timings.

Freely usable; cite DSN-2009. Mirror used here: the CSV from
github.com/LesCadets/keystroke-dynamics-benchmark-dataset (the CMU site is
not reachable from the cloud sandbox).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

import numpy as np

from ...features import code_id
from ...schema import Session
from ..store import KeystrokeStore, StoreBuilder
from ._util import session

PROMPT = ".tie5Roanl"
KEYS = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Enter"]
CODES = ["Period", "KeyT", "KeyI", "KeyE", "Digit5", "KeyR", "KeyO", "KeyA", "KeyN", "KeyL", "Enter"]
_H = ["H.period", "H.t", "H.i", "H.e", "H.five", "H.Shift.r", "H.o", "H.a", "H.n", "H.l", "H.Return"]
_DD = ["DD.period.t", "DD.t.i", "DD.i.e", "DD.e.five", "DD.five.Shift.r", "DD.Shift.r.o",
       "DD.o.a", "DD.a.n", "DD.n.l", "DD.l.Return"]


def _rows(path):
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            h = np.array([float(r[c]) for c in _H]) * 1000.0
            dd = np.array([float(r[c]) for c in _DD]) * 1000.0
            press = np.concatenate([[0.0], np.cumsum(dd)])
            sess, rep = int(r["sessionIndex"]), int(r["rep"])
            yield f"cmu:{r['subject']}/s{sess}/r{rep}", f"cmu:{r['subject']}", press, press + h, sess, rep


def iter_sessions(path: str | Path) -> Iterator[Session]:
    for sid, uid, p, r, sess, rep in _rows(path):
        yield session(sid, uid, p, r, CODES, KEYS, source="cmu", device="desktop", prompt=PROMPT,
                      capture_session=sess, rep=rep)


def to_store(path: str | Path) -> KeystrokeStore:
    b = StoreBuilder()
    ids = [code_id(c) for c in CODES]
    for sid, uid, p, r, _, _ in _rows(path):
        b.add_keystrokes(sid, uid, p, r, ids, "desktop")
    return b.build()
