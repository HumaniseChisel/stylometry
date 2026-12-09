"""BKSD, Bilingual Keystroke Dynamics Dataset (Altwaijry, MIT licence,
github.com/ntwaijry/BKSD): fixed passwords and phrases in English and Arabic.

Each CSV row is one repetition with H.i / DD.i_j columns in ms. The typed
text is not given, so every code is "Unidentified" and only timing is usable.
Subjects are labelled e.g. S12a / S12e (Arabic / English task). We ASSUME the
number identifies the same person across languages; the dataset README does
not say.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from ...features import code_id
from ...schema import Session
from ..store import KeystrokeStore, StoreBuilder
from ._util import session


def _rows(root):
    for f in sorted(Path(root).glob("*/*.csv")):
        task = f.parent.name
        with open(f, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.DictReader(fh)
            hcols = sorted((c for c in rd.fieldnames or [] if re.fullmatch(r"H\.\d+", c)),
                           key=lambda c: int(c.split(".")[1]))
            ddcols = [f"DD.{i}_{i + 1}" for i in range(1, len(hcols))]
            for rep, r in enumerate(rd):
                try:
                    h = np.array([float(r[c]) for c in hcols])
                    dd = np.array([float(r[c]) for c in ddcols])
                except (ValueError, KeyError, TypeError):
                    continue
                press = np.concatenate([[0.0], np.cumsum(dd)])
                user = r["user"].strip()
                person = re.sub(r"[^0-9]", "", user) or user
                yield f"bksd:{task}/{user}/r{rep}", f"bksd:{person}", press, press + h, task


def iter_sessions(root: str | Path) -> Iterator[Session]:
    for sid, uid, p, r, task in _rows(root):
        yield session(sid, uid, p, r, ["Unidentified"] * len(p), source="bksd", device="desktop",
                      task=task)


def to_store(root: str | Path) -> KeystrokeStore:
    b = StoreBuilder()
    unk = code_id("Unidentified")
    for sid, uid, p, r, _ in _rows(root):
        b.add_keystrokes(sid, uid, p, r, [unk] * len(p), "desktop")
    return b.build()
