import json
import math
from pathlib import Path

import pytest

from capture import presses, validate_session
from capture.convert_v1 import convert_dir
from capture.legacy import key_to_code, legacy_to_session, session_to_legacy_logs

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "sessions"
SPEC = ROOT / "docs" / "specs" / "event-schema.json"
V1_DATA = ROOT / "backend" / "model" / "src" / "model" / "data"


@pytest.mark.parametrize("path", sorted((FIXTURES / "valid").glob("*.json")), ids=lambda p: p.name)
def test_valid_fixtures(path):
    assert validate_session(json.loads(path.read_text())) == []


@pytest.mark.parametrize("path", sorted((FIXTURES / "invalid").glob("*.json")), ids=lambda p: p.name)
def test_invalid_fixtures(path):
    d = json.loads(path.read_text())
    assert validate_session(d) != []
    assert validate_session(d, strict_pairing=False) != []


@pytest.mark.parametrize("path", sorted((FIXTURES / "strict_only").glob("*.json")), ids=lambda p: p.name)
def test_strict_only_fixtures(path):
    d = json.loads(path.read_text())
    assert validate_session(d) != []
    assert validate_session(d, strict_pairing=False) == []


def _spec_problems(d):
    """Problems according to the spec's own JSON Schema plus its sort rule."""
    jsonschema = pytest.importorskip("jsonschema")
    v = jsonschema.Draft202012Validator(json.loads(SPEC.read_text()))
    probs = [e.message for e in v.iter_errors(d)]
    ts = [e.get("t") for e in d.get("events", []) if isinstance(e, dict)]
    if all(isinstance(t, (int, float)) for t in ts) and any(b < a for a, b in zip(ts, ts[1:])):
        probs.append("not sorted")
    return probs


@pytest.mark.skipif(not SPEC.exists(), reason="spec not present")
@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*/*.json")), ids=lambda p: p.parent.name + "/" + p.name)
def test_fixtures_agree_with_spec_json_schema(path):
    d = json.loads(path.read_text())
    spec_ok = not _spec_problems(d)
    ours_ok = not validate_session(d, strict_pairing=False)
    assert spec_ok == ours_ok, _spec_problems(d)


def test_rejects_bool_and_nan_times():
    base = {"session_id": "s", "user_id": "u"}
    assert validate_session({**base, "events": [{"type": "down", "code": "KeyA", "key": "a", "t": True}]})
    assert validate_session({**base, "events": [{"type": "down", "code": "KeyA", "key": "a", "t": math.nan}]})


def test_presses_pairs_overlaps():
    s = json.loads((FIXTURES / "valid" / "overlap.json").read_text())
    ps = presses(s["events"])
    assert [p.code for p in ps] == ["KeyT", "KeyH", "ShiftLeft", "KeyE"]
    assert ps[1].down - ps[0].up == pytest.approx(-9.75)
    assert ps[0].hold == pytest.approx(70.25)


def test_key_to_code():
    assert key_to_code("a") == "KeyA"
    assert key_to_code("A") == "KeyA"
    assert key_to_code(" ") == "Space"
    assert key_to_code("7") == "Digit7"
    assert key_to_code("?") == "Slash"
    assert key_to_code("é") == "Unidentified"


def _log(key, down, hold, flight=0.0):
    return {"key": key, "keyDownTime": down, "holdTime": hold, "flightTime": flight}


def test_legacy_recovers_negative_flight_and_order():
    # Logged in release order: 'h' released before 't' though 't' was pressed first.
    sample = {
        "name": "alice",
        "keystrokeLogs": [
            _log("h", 150.0, 40.0),  # 150-190
            _log("t", 100.0, 120.0),  # 100-220 (overlaps 'h')
            _log("e", 210.0, 50.0, 0),  # 210-260: real flight from 't' up = -10, stored as 0
            _log("g", 5.0, 7000.0),  # stale
        ],
    }
    s, rep = legacy_to_session(sample, "abc", prompt="the")
    assert validate_session(s) == []
    assert rep.dropped_stale == 1
    assert rep.reordered
    assert rep.text == "the" and rep.matches_prompt
    assert rep.stored_flight_clamped == 3  # h->t, t->e and the stale g were all stored as 0
    ps = presses(s["events"])
    assert [p.key for p in ps] == ["t", "h", "e"]
    assert ps[2].down - ps[0].up == pytest.approx(-10)
    assert [e["type"] + e["code"] for e in s["events"]] == [
        "downKeyT", "downKeyH", "upKeyH", "downKeyE", "upKeyT", "upKeyE",
    ]


def test_legacy_zero_hold_keeps_down_before_up():
    s, _ = legacy_to_session({"keystrokeLogs": [_log("a", 10, 0), _log("b", 10, 5)]}, "z", "u", prompt="ab")
    assert validate_session(s) == []


def test_legacy_truncated_flag():
    s, rep = legacy_to_session({"keystrokeLogs": [_log("t", 0, 50), _log("h", 80, 50)]}, "z", "u")
    assert rep.truncated and not rep.matches_prompt


def test_session_to_legacy_logs_matches_v1_conventions():
    s = json.loads((FIXTURES / "valid" / "overlap.json").read_text())
    logs = session_to_legacy_logs(s)
    syn = json.loads((FIXTURES / "valid" / "synthetic.json").read_text())
    assert session_to_legacy_logs(syn) == []  # the only press has a made-up release
    assert [l["key"] for l in logs] == ["t", "h", "E"]  # Shift left out; key at press time
    assert logs[1]["flightTime"] == 0.0  # overlap clamped like v1
    assert session_to_legacy_logs(s, clamp_flight=False)[1]["flightTime"] == pytest.approx(-9.75)


@pytest.mark.skipif(not V1_DATA.exists(), reason="v1 data not present")
def test_convert_committed_v1_data(tmp_path):
    stats = convert_dir(V1_DATA, tmp_path)
    assert stats["problems"] == []
    assert stats["totals"]["files"] == 200
    # Every overlap the clamp hid is back.
    assert stats["totals"]["overlaps_recovered"] > 1000
    for f in tmp_path.glob("*/*.json"):
        s = json.loads(f.read_text())
        assert validate_session(s) == []
        if SPEC.exists():
            assert _spec_problems(s) == []
        # Round trip: rebuilt v1 hold times equal the originals.
        orig = json.loads((V1_DATA / f.parent.name / f.name).read_text())["keystrokeLogs"]
        holds = sorted(round(l["holdTime"], 3) for l in orig if l["holdTime"] <= 1000)
        assert sorted(round(p.hold, 3) for p in presses(s["events"])) == pytest.approx(holds, abs=2e-3)
