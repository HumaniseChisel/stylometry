"""API tests for POST /sessions. Run without torch: the model is optional.

    cd backend && PYTHONPATH=api/src:capture/src python -m pytest api/tests
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sessions"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_STORE", "local")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    import api.sessions as sessions

    sessions._store = None
    from api.main import app

    c = TestClient(app)
    c.root = tmp_path
    return c


def fixture(name):
    return json.loads((FIXTURES / "valid" / name).read_text())


def test_stores_valid_session(client):
    s = fixture("overlap.json")
    r = client.post("/sessions", json=s)
    assert r.status_code == 201, r.text
    saved = json.loads((client.root / "site" / "alice" / "fx-overlap.json").read_text())
    assert saved["events"] == s["events"]
    assert "received_at" in saved["meta"]


def test_duplicate_is_not_overwritten(client):
    s = fixture("overlap.json")
    assert client.post("/sessions", json=s).status_code == 201
    s2 = dict(s, events=s["events"][:2] + s["events"][2:])
    s2["user_id"] = "alice"
    r = client.post("/sessions", json=s2)
    assert r.status_code == 200 and r.json()["duplicate"] is True


@pytest.mark.parametrize(
    "path",
    sorted((FIXTURES / "invalid").glob("*.json")) + sorted((FIXTURES / "strict_only").glob("*.json")),
    ids=lambda p: p.parent.name + "/" + p.name,
)
def test_rejects_invalid(client, path):
    r = client.post("/sessions", content=path.read_bytes(), headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert not any(client.root.rglob("*.json"))


def test_rejects_other_sources(client):
    s = fixture("synthetic.json")  # no source
    assert client.post("/sessions", json=s).status_code == 422


def test_rejects_non_json(client):
    assert client.post("/sessions", content=b"nope").status_code == 400


def test_path_safety(client):
    s = fixture("minimal.json")
    s["user_id"] = "../../etc"
    s["source"] = "site"
    assert client.post("/sessions", json=s).status_code == 201
    assert (client.root / "site" / "etc" / "fx-min.json").exists()
    s["session_id"] = "../x"
    assert client.post("/sessions", json=s).status_code == 422


def test_inference_session_without_model_is_503_not_crash(client):
    import api.main as main

    if main.model is not None:
        pytest.skip("model loaded")
    assert client.post("/inference/session", json=fixture("overlap.json")).status_code == 503
