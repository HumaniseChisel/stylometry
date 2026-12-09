import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from kseval import cli
from kseval.data import from_legacy_v1, load_sessions, load_splits, make_splits, save_splits, validate_session
from kseval.encoder import HandcraftedEncoder, RandomEncoder, embed_all, keystroke_table
from kseval.protocol import EvalConfig, evaluate_embeddings
from kseval.synthetic import synthetic_sessions

REPO = Path(__file__).resolve().parents[2]


def test_validate_session():
    good = {"session_id": "s", "user_id": "u", "events": [{"type": "down", "code": "KeyA", "key": "a", "t": 1.0}]}
    assert validate_session(good) == []
    bad = {"session_id": "s", "user_id": "u", "events": [
        {"type": "down", "code": "KeyA", "t": 5.0}, {"type": "press", "code": "KeyA", "t": 1.0}]}
    probs = validate_session(bad)
    assert any("type" in p for p in probs) and any("time-ordered" in p for p in probs)


def test_splits(tmp_path):
    sp = make_splits([f"u{i}" for i in range(100)], seed=3)
    assert sp == make_splits([f"u{i}" for i in reversed(range(100))], seed=3)
    assert len(sp["test"]) == 20 and len(sp["val"]) == 10
    p = tmp_path / "splits.json"
    save_splits(sp, p, seed=3)
    assert load_splits(p)["test"] == sp["test"]
    p.write_text(json.dumps({"train": ["a", "b"], "test": ["b"]}))
    with pytest.raises(ValueError, match="open-set"):
        load_splits(p)


def test_load_sessions_dir_and_duplicates(tmp_path):
    ss = synthetic_sessions(3, 2, 10, seed=0)
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(s) for s in ss[:4]))
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.json").write_text(json.dumps(ss[4:]))
    (tmp_path / "splits.json").write_text("{}")
    assert len(load_sessions(tmp_path)) == 6
    assert len(load_sessions(tmp_path, users=["u0000"])) == 2
    (tmp_path / "dup.json").write_text(json.dumps(ss[0]))
    with pytest.raises(ValueError, match="duplicate"):
        load_sessions(tmp_path)


def test_legacy_v1_conversion():
    files = sorted((REPO / "backend/model/src/model/data/michael").glob("*.json"))
    if not files:
        pytest.skip("v1 data not present")
    s = from_legacy_v1(json.loads(files[0].read_text()), "x")
    assert validate_session(s) == [] and s["user_id"] == "michael"


def test_keystroke_table_rollover():
    ev = [
        {"type": "down", "code": "KeyA", "key": "a", "t": 0},
        {"type": "down", "code": "KeyB", "key": "b", "t": 50},
        {"type": "up", "code": "KeyA", "key": "a", "t": 80},
        {"type": "down", "code": "KeyB", "key": "b", "t": 90},  # auto-repeat, ignored
        {"type": "up", "code": "KeyB", "key": "b", "t": 120},
    ]
    ks = keystroke_table({"events": ev})
    assert [(k["key"], k["down"], k["up"]) for k in ks] == [("a", 0, 80), ("b", 50, 120)]


def test_embed_all_contract():
    class Bad:
        def embed(self, s):
            return np.ones((len(s), 4))

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        E = embed_all(Bad(), [{"session_id": i} for i in range(5)], batch_size=2)
    np.testing.assert_allclose(np.linalg.norm(E, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError):
        embed_all(Bad(), [{}], renormalize=False)

    class Wrong:
        def embed(self, s):
            return np.ones((1, 4))

    with pytest.raises(ValueError):
        embed_all(Wrong(), [{}, {}])


def test_handcrafted_beats_random_on_synthetic():
    ss = synthetic_sessions(40, 12, 80, separability=2.0, seed=1)
    train = [s for s in ss if int(s["user_id"][1:]) < 20]
    test = [s for s in ss if int(s["user_id"][1:]) >= 20]
    users = [s["user_id"] for s in test]
    cfg = EvalConfig(ks=(5,), det_points=0)
    hc = evaluate_embeddings(embed_all(HandcraftedEncoder().fit(train), test), users, cfg)
    rnd = evaluate_embeddings(embed_all(RandomEncoder(), test), users, cfg)
    e_hc = hc["results"]["k=5"]["none"]["verification"]["eer"]
    e_rnd = rnd["results"]["k=5"]["none"]["verification"]["eer"]
    assert e_hc < 0.15 < 0.35 < e_rnd


def test_cli_end_to_end(tmp_path):
    data = tmp_path / "data"
    assert cli.main(["synth", "--out", str(data), "--users", "40", "--sessions", "16", "--keys", "60"]) == 0
    out = tmp_path / "out"
    rc = cli.main(["run", "--data", str(data), "--splits", str(data / "splits.json"), "--encoder", "handcrafted",
                   "--out", str(out), "--norm", "none", "snorm"])
    assert rc == 0
    res = json.loads((out / "results.json").read_text())
    assert set(res["protocol"]["results"]) == {"k=1", "k=5"}
    assert set(res["protocol"]["results"]["k=5"]) == {"none", "snorm"}
    assert "kvc" in res and (out / "summary.md").exists() and (out / "det.png").exists()


def test_cli_custom_encoder_spec(tmp_path, monkeypatch):
    data = tmp_path / "data"
    cli.main(["synth", "--out", str(data), "--users", "20", "--sessions", "8", "--keys", "30"])
    rc = cli.main(["run", "--data", str(data), "--splits", str(data / "splits.json"),
                   "--encoder", "kseval.encoder:RandomEncoder", "--encoder-arg", "dim=16",
                   "--out", str(tmp_path / "o"), "--norm", "none", "--k", "1", "--no-kvc"])
    assert rc == 0
