import numpy as np
import pytest

from keystroke import splits as S
from keystroke.datasets.keymaps import char_to_code, keycode_to_code
from keystroke.datasets.loaders._util import events_from_triples, session
from keystroke.datasets.store import (KeystrokeStore, StoreBuilder, pad_batch, store_features)
from keystroke.features import code_id, featurize
from keystroke.schema import Event, Session


def _ev(t, typ, code, repeat=False):
    return Event(type=typ, code=code, key=code[-1].lower(), t=float(t), repeat=repeat)


def _sess(events, sid="s", uid="u"):
    return Session(session_id=sid, user_id=uid, source="test", device="desktop", events=events)


def test_store_features_match_spec_featurize():
    s = _sess([
        _ev(0, "down", "KeyA"), _ev(50, "down", "KeyB"),          # rollover
        _ev(60, "down", "KeyB", repeat=True),                     # auto-repeat, dropped
        _ev(80, "up", "KeyA"), _ev(120, "up", "KeyB"),
        _ev(300, "down", "KeyC"), _ev(310, "up", "KeyC"),
        _ev(400, "down", "KeyD"),                                 # never released
    ])
    b = StoreBuilder()
    assert b.add_session(s)
    st = b.build()
    f = store_features(st)
    ref = featurize(s)
    assert st.code.tolist() == ref["codes"][: len(st.code)].tolist()
    assert np.allclose(f[:, :6], ref["x"][: len(f)], atol=1e-5)


def test_negative_up_down_survives():
    b = StoreBuilder()
    b.add_keystrokes("s", "u", [0, 50], [80, 120], [code_id("KeyA"), code_id("KeyB")])
    f = store_features(b.build())
    # ud of the 2nd key = 50 - 80 = -30 ms, kept negative
    assert f[1, 2] < 0 and np.isclose(f[1, 8], -0.03)
    assert f[0, 11] == 1 and f[1, 11] == 0


def test_store_roundtrip_subset_and_crop(tmp_path):
    b = StoreBuilder()
    for i in range(5):
        b.add_keystrokes(f"s{i}", f"u{i % 2}", np.arange(i + 1) * 100.0, np.arange(i + 1) * 100.0 + 60,
                         [code_id("KeyA")] * (i + 1))
    st = b.build()
    st.save(tmp_path / "x.npz")
    st2 = KeystrokeStore.load(tmp_path / "x.npz")
    sub = st2.subset(np.array([4, 1]))
    assert sub.lengths().tolist() == [5, 2] and sub.session_ids.tolist() == ["s4", "s1"]
    f = store_features(st2)
    X, K, lens = pad_batch(f, st2.code, st2.offsets, np.array([0, 4]), 3)
    assert lens.tolist() == [1, 3] and K[0, 1] == 0
    X, K, lens = pad_batch(f, st2.code, st2.offsets, np.array([4]), 3, starts=[2])
    assert lens.tolist() == [3] and X[0, 0, 11] == 1 and X[0, 0, 1] == 0 and X[0, 1, 1] != 0


def test_key_maps():
    assert keycode_to_code(65) == "KeyA" and keycode_to_code(190) == "Period"
    assert char_to_code("A") == ("KeyA", True) and char_to_code("!") == ("Digit1", True)


def test_splits_disjoint(tmp_path):
    sp = S.make([f"u{i}" for i in range(100)], 0.1, 0.2, seed=1, dataset="x")
    S.check(sp)
    assert len(sp["test"]) == 20 and len(sp["val"]) == 10 and len(sp["train"]) == 70
    S.save(sp, tmp_path / "x.json")
    assert S.load(tmp_path / "x.json") == sp
    with pytest.raises(ValueError):
        S.check({"train": ["a"], "val": [], "test": ["a"]})
    idx = S.indices(np.array(["u0", "u1", sp["test"][0]]), sp)
    assert 2 in idx["test"].tolist()


def test_events_from_triples_orders_events():
    ev = events_from_triples([0, 50], [80, 120], ["KeyA", "KeyB"])
    assert [e.t for e in ev] == [0, 50, 80, 120]
    s = session("s", "u", [0, 50], [80, 120], ["KeyA", "KeyB"], source="t", device="desktop")
    assert s.user_id == "u" and len(s.events) == 4
