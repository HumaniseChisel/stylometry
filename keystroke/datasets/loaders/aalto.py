"""Aalto typing datasets.

Desktop: "Observations on Typing from 136 Million Keystrokes" (Dhakal et al.,
CHI 2018), 168k participants, one `<PARTICIPANT_ID>_keystrokes.txt` per
participant (tab separated) with columns
    PARTICIPANT_ID TEST_SECTION_ID SENTENCE USER_INPUT KEYSTROKE_ID
    PRESS_TIME RELEASE_TIME LETTER KEYCODE
Mobile: Typing37k / ITE (Palin et al. 2019; Leino et al. 2024) uses the same
idea with per-participant logs; column names are detected from the header.

One TEST_SECTION_ID (one typed sentence, ~70 keystrokes) becomes one session,
as in TypeNet and KVC. KEYCODE is the legacy JS keyCode, mapped to `code`.

Reads a directory of .txt files or the .zip directly, in parallel.
"""
from __future__ import annotations

import csv
import io
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np

from ...features import code_id
from ...schema import Session
from ..keymaps import keycode_to_code
from ..store import KeystrokeStore, StoreBuilder
from ._util import session

_ALIASES = {
    "participant": ("PARTICIPANT_ID",),
    "section": ("TEST_SECTION_ID",),
    "press": ("PRESS_TIME", "PRESS_TIME_MS"),
    "release": ("RELEASE_TIME", "RELEASE_TIME_MS"),
    "keycode": ("KEYCODE", "KEY_CODE"),
    "letter": ("LETTER", "DATA", "KEY"),
    "sentence": ("SENTENCE",),
}


def _col(header: list[str], name: str) -> int | None:
    up = [h.strip().upper() for h in header]
    for a in _ALIASES[name]:
        if a in up:
            return up.index(a)
    return None


def parse_text(text: str, device: str) -> list[tuple]:
    """Parse one participant file -> [(sid, uid, press, release, code_ids, codes, letters, prompt)]."""
    rows = list(csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows:
        return []
    hdr = rows[0]
    ip, isec, ipr, irl, ikc, ilt, isn = (_col(hdr, n) for n in ("participant", "section", "press",
                                         "release", "keycode", "letter", "sentence"))
    if None in (ip, isec, ipr, irl, ikc):
        return []
    need = max(ip, isec, ipr, irl, ikc)
    groups: dict[str, list] = {}
    prompts: dict[str, str] = {}
    uid = None
    for r in rows[1:]:
        if len(r) <= need:
            continue  # malformed line (sentences with tabs etc.)
        try:
            p, rl, kc = float(r[ipr]), float(r[irl]), int(float(r[ikc]))
        except ValueError:
            continue
        uid = r[ip]
        letter = r[ilt] if ilt is not None and len(r) > ilt else ""
        groups.setdefault(r[isec], []).append((p, rl, kc, letter))
        if isn is not None and len(r) > isn:
            prompts.setdefault(r[isec], r[isn])
    out = []
    for sec, ks in groups.items():
        ks.sort(key=lambda x: x[0])
        press = np.array([k[0] for k in ks])
        release = np.array([k[1] for k in ks])
        release[release < press] = np.nan
        codes = [keycode_to_code(k[2]) for k in ks]
        out.append((f"aalto-{device}:{uid}/{sec}", f"aalto-{device}:{uid}", press, release,
                    np.array([code_id(c) for c in codes], dtype=np.int16), codes,
                    [k[3] for k in ks], prompts.get(sec)))
    return out


def _members(path: Path) -> list[str]:
    if path.is_dir():
        return sorted(str(p) for p in path.rglob("*_keystrokes.txt"))
    with zipfile.ZipFile(path) as z:
        return sorted(n for n in z.namelist() if n.endswith("_keystrokes.txt"))


def _read_chunk(args) -> list[tuple]:
    path, names, device = args
    path = Path(path)
    out = []
    if path.is_dir():
        for n in names:
            out.extend(parse_text(Path(n).read_text(encoding="utf-8", errors="replace"), device))
    else:
        with zipfile.ZipFile(path) as z:
            for n in names:
                out.extend(parse_text(z.read(n).decode("utf-8", errors="replace"), device))
    return out


def _iter_parsed(path, device, max_participants=None, workers=None):
    path = Path(path)
    names = _members(path)
    if max_participants:
        names = names[:max_participants]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    chunks = [names[i:i + 200] for i in range(0, len(names), 200)]
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_read_chunk, [(str(path), c, device) for c in chunks]):
            yield from res


def iter_sessions(path: str | Path, device: str = "desktop",
                  max_participants: int | None = None) -> Iterator[Session]:
    for sid, uid, press, release, _, codes, letters, prompt in _iter_parsed(path, device, max_participants):
        yield session(sid, uid, press, release, codes, letters, source=f"aalto-{device}",
                      device=device, prompt=prompt)


def to_store(path: str | Path, device: str = "desktop", max_participants: int | None = None,
             min_keys: int = 10) -> KeystrokeStore:
    b = StoreBuilder(min_keys=min_keys)
    for sid, uid, press, release, ids, *_ in _iter_parsed(path, device, max_participants):
        b.add_keystrokes(sid, uid, press, release, ids, device)
    return b.build()
