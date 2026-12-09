import math
from pathlib import Path

import numpy as np

from keystroke.features import featurize, pair_keystrokes
from keystroke.schema import Session, iter_sessions, validate

LEGACY = Path(__file__).resolve().parents[1] / "backend/model/src/model/data"


def _session(events):
    return Session.from_dict({"session_id": "s", "user_id": "u", "events": events})


def test_overlap_gives_negative_ud():
    s = _session([
        {"type": "down", "code": "KeyA", "t": 0},
        {"type": "down", "code": "KeyB", "t": 50},
        {"type": "up", "code": "KeyA", "t": 80},
        {"type": "up", "code": "KeyB", "t": 120},
    ])
    keys = pair_keystrokes(s)
    assert [k[0] for k in keys] == ["KeyA", "KeyB"]
    f = featurize(s)
    # ud for B = 50 - 80 = -30 ms -> negative after signed log
    assert f["x"][1, 2] < 0
    assert math.isclose(f["x"][1, 2], -np.log1p(3.0), rel_tol=1e-5)


def test_repeat_and_orphan_dropped():
    s = _session([
        {"type": "up", "code": "KeyZ", "t": 0},
        {"type": "down", "code": "KeyA", "t": 1},
        {"type": "down", "code": "KeyA", "t": 30},
        {"type": "up", "code": "KeyA", "t": 60},
    ])
    assert len(pair_keystrokes(s)) == 1


def test_padding_and_mask():
    s = _session([{"type": "down", "code": "KeyA", "t": 0}, {"type": "up", "code": "KeyA", "t": 9}])
    f = featurize(s, max_len=8)
    assert f["x"].shape == (8, 6) and f["mask"].sum() == 1 and f["codes"][1] == 0


def test_legacy_site_data_valid():
    sessions = list(iter_sessions(LEGACY))
    assert len(sessions) == 200
    assert {s.user_id for s in sessions} == {"Hussein", "michael"}
    assert not validate(sessions[0].to_dict())


def test_validate_reports_bad_t_without_raising():
    d = {"session_id": "s", "user_id": "u",
         "events": [{"type": "down", "code": "KeyA", "t": "12"}, {"type": "up", "code": "KeyA", "t": 30}]}
    assert validate(d)
    assert validate({"session_id": "s", "user_id": "u", "events": "nope"})
