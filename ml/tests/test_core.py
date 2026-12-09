import numpy as np
import pytest

from ksd.features import keystroke_features, pad_sessions
from ksd.keys import char_to_code, code_id, keycode_to_code
from ksd.metrics import eer
from ksd.schema import SchemaError, events_from_triples, make_session, pair_events, validate
from ksd.splits import check_disjoint, make_splits
from ksd.store import KeystrokeStore, StoreBuilder


def test_pairing_handles_rollover_and_autorepeat():
    ev = [
        {"type": "down", "code": "KeyA", "key": "a", "t": 0},
        {"type": "down", "code": "KeyB", "key": "b", "t": 50},   # rollover: B down before A up
        {"type": "down", "code": "KeyB", "key": "b", "t": 60},   # auto-repeat, dropped
        {"type": "up", "code": "KeyA", "key": "a", "t": 80},
        {"type": "up", "code": "KeyB", "key": "b", "t": 120},
        {"type": "down", "code": "KeyC", "key": "c", "t": 200},  # never released
    ]
    validate(make_session("s", "u", ev))
    k = pair_events(ev)
    assert k.press.tolist() == [0, 50, 200]
    assert k.release[:2].tolist() == [80, 120] and np.isnan(k.release[2])


def test_negative_up_down_survives():
    b = StoreBuilder()
    b.add_keystrokes("s", "u", [0, 50], [80, 120], [code_id("KeyA"), code_id("KeyB")])
    f = keystroke_features(b.build())
    # ud for the 2nd key = 50 - 80 = -30 ms, kept negative (v1 clamped it)
    assert f[1, 2] < 0 and np.isclose(f[1, 7], -0.03)
    assert f[0, 10] == 1 and f[1, 10] == 0


def test_validate_rejects_unordered():
    with pytest.raises(SchemaError):
        validate(make_session("s", "u", [{"type": "down", "code": "KeyA", "key": "a", "t": 5},
                                         {"type": "up", "code": "KeyA", "key": "a", "t": 1}]))


def test_store_roundtrip_and_subset(tmp_path):
    b = StoreBuilder()
    for i in range(5):
        b.add_keystrokes(f"s{i}", f"u{i % 2}", np.arange(i + 1) * 100.0, np.arange(i + 1) * 100.0 + 60,
                         [code_id("KeyA")] * (i + 1))
    st = b.build()
    st.save(tmp_path / "x.npz")
    st2 = KeystrokeStore.load(tmp_path / "x.npz")
    sub = st2.subset(np.array([4, 1]))
    assert sub.lengths().tolist() == [5, 2] and sub.session_ids.tolist() == ["s4", "s1"]
    f = keystroke_features(st2)
    X, K, lens = pad_sessions(f, st2.code, st2.offsets, np.array([0, 4]), 3)
    assert lens.tolist() == [1, 3] and K[0, 1] == 0


def test_key_maps():
    assert keycode_to_code(65) == "KeyA" and keycode_to_code(190) == "Period"
    assert char_to_code("A") == ("KeyA", True) and char_to_code("!") == ("Digit1", True)


def test_eer():
    assert eer(np.array([1.0, 0.9]), np.array([0.1, 0.2])) == 0.0
    assert abs(eer(np.array([0.0, 1.0]), np.array([0.0, 1.0])) - 0.5) < 1e-9


def test_splits_disjoint():
    sp = make_splits([f"u{i}" for i in range(100)], 0.1, 0.2, seed=1)
    check_disjoint(sp)
    assert len(sp["test"]) == 20 and len(sp["val"]) == 10 and len(sp["train"]) == 70


def test_events_from_triples_orders_events():
    ev = events_from_triples([0, 50], [80, 120], ["KeyA", "KeyB"])
    assert [e["t"] for e in ev] == [0, 50, 80, 120]
