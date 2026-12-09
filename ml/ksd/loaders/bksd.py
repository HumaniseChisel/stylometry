"""BKSD, Bilingual Keystroke Dynamics Dataset (Altwaijry, MIT licence).

Fixed-text password and phrase tasks in English and Arabic. Each CSV row is
one repetition with H.i / DD.i_j / UD.i_j columns in ms and a `user` column.
The typed text is not given, so key codes are "Unidentified": only timing
is usable from this set.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from ..keys import code_id
from ..schema import Session, events_from_triples, make_session
from ..store import KeystrokeStore, StoreBuilder


def _rows(root: str | Path):
    root = Path(root)
    for f in sorted(root.glob("*/*.csv")):
        task = f.parent.name  # e.g. Password-English
        with open(f, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.DictReader(fh)
            hcols = sorted((c for c in rd.fieldnames if re.fullmatch(r"H\.\d+", c)),
                           key=lambda c: int(c.split(".")[1]))
            n = len(hcols)
            ddcols = [f"DD.{i}_{i + 1}" for i in range(1, n)]
            for rep, r in enumerate(rd):
                try:
                    h = np.array([float(r[c]) for c in hcols])
                    dd = np.array([float(r[c]) for c in ddcols])
                except (ValueError, KeyError, TypeError):
                    continue
                press = np.concatenate([[0.0], np.cumsum(dd)])
                user = r["user"].strip()
                # subjects are labelled e.g. S12a / S12e by language (Arabic /
                # English); we ASSUME the number identifies the person across
                # languages (the dataset README does not say)
                person = re.sub(r"[^0-9]", "", user) or user
                yield (f"bksd:{task}/{user}/r{rep}", f"bksd:{person}", press, press + h, task)


def iter_sessions(root: str | Path) -> Iterator[Session]:
    for sid, uid, press, release, task in _rows(root):
        codes = ["Unidentified"] * len(press)
        yield make_session(sid, uid, events_from_triples(press, release, codes),
                           device="desktop", dataset="bksd", text_id=task)


def to_store(root: str | Path) -> KeystrokeStore:
    b = StoreBuilder()
    unk = code_id("Unidentified")
    for sid, uid, press, release, _ in _rows(root):
        b.add_keystrokes(sid, uid, press, release, [unk] * len(press), "desktop")
    return b.build()
