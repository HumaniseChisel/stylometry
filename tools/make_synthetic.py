"""Synthetic keystroke users for smoke tests ONLY (never for reported numbers).

Each user has a global speed, per-key hold offsets and per-digraph flight offsets; sessions are
random words. Writes spec-1 JSONL.  python tools/make_synthetic.py out.jsonl --users 300
"""
import argparse
import json
import string

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--users", type=int, default=300)
ap.add_argument("--sessions", type=int, default=15)
ap.add_argument("--keys", type=int, default=80)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
letters = string.ascii_lowercase + " "
codes = {c: ("Space" if c == " " else "Key" + c.upper()) for c in letters}
n = len(letters)
with open(a.out, "w") as fh:
    for u in range(a.users):
        speed = rng.lognormal(0, 0.25)
        hold = 90 * rng.lognormal(0, 0.15, n) * rng.lognormal(0, 0.15)
        flight = 120 * speed * rng.lognormal(0, 0.35, (n, n))
        for s in range(a.sessions):
            text = rng.choice(list(letters), size=a.keys, p=None)
            t, ev, prev = 0.0, [], None
            for ch in text:
                i = letters.index(ch)
                t += (flight[letters.index(prev), i] if prev else 0) * rng.lognormal(0, 0.3)
                h = hold[i] * rng.lognormal(0, 0.2)
                ev += [{"type": "down", "code": codes[ch], "t": round(t, 1)},
                       {"type": "up", "code": codes[ch], "t": round(t + h, 1)}]
                prev = ch
            ev.sort(key=lambda e: e["t"])
            fh.write(json.dumps({"session_id": f"u{u}s{s}", "user_id": f"u{u}", "source": "synthetic",
                                 "events": ev}) + "\n")
