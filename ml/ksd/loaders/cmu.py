"""CMU Keystroke Dynamics Benchmark (Killourhy & Maxion, DSN 2009).

51 subjects type ".tie5Roanl" + Return 400 times over 8 sessions. The CSV
ships derived timings (H = hold, DD = down-down, UD = up-down, in seconds),
from which raw events are reconstructed exactly: down_0 = 0,
down_i = down_{i-1} + DD_i, up_i = down_i + H_i.

Each repetition becomes one schema session (11 keystrokes). The capital R is
typed with Shift, but the data has no Shift timings, so it appears as KeyR.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

import numpy as np

from ..keys import code_id
from ..schema import Session, events_from_triples, make_session
from ..store import KeystrokeStore, StoreBuilder

KEYS = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Enter"]
CODES = ["Period", "KeyT", "KeyI", "KeyE", "Digit5", "KeyR", "KeyO", "KeyA", "KeyN", "KeyL", "Enter"]
_HCOLS = ["H.period", "H.t", "H.i", "H.e", "H.five", "H.Shift.r", "H.o", "H.a", "H.n", "H.l", "H.Return"]
_DDCOLS = ["DD.period.t", "DD.t.i", "DD.i.e", "DD.e.five", "DD.five.Shift.r", "DD.Shift.r.o",
           "DD.o.a", "DD.a.n", "DD.n.l", "DD.l.Return"]


def _rows(path: str | Path):
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            h = np.array([float(r[c]) for c in _HCOLS]) * 1000.0
            dd = np.array([float(r[c]) for c in _DDCOLS]) * 1000.0
            press = np.concatenate([[0.0], np.cumsum(dd)])
            sid = f"cmu:{r['subject']}/s{int(r['sessionIndex'])}/r{int(r['rep'])}"
            yield sid, f"cmu:{r['subject']}", press, press + h, int(r["sessionIndex"])


def iter_sessions(path: str | Path) -> Iterator[Session]:
    for sid, uid, press, release, sess in _rows(path):
        yield make_session(sid, uid, events_from_triples(press, release, CODES, KEYS),
                           device="desktop", dataset="cmu", text_id="tie5Roanl",
                           capture_session=sess)


def to_store(path: str | Path) -> KeystrokeStore:
    b = StoreBuilder()
    ids = [code_id(c) for c in CODES]
    for sid, uid, press, release, _ in _rows(path):
        b.add_keystrokes(sid, uid, press, release, ids, "desktop")
    return b.build()
