"""R-11: HTTP Basic on everything but /health; switched off by STAND_AUTH=off."""
import base64
import importlib
import json

from fastapi.testclient import TestClient


def _client(tmp_path, monkeypatch, **env):
    mock = tmp_path / "mock" / "archive" / "data"
    mock.mkdir(parents=True, exist_ok=True)
    (mock / "vehicles.json").write_text(json.dumps({"vehicles": []}), encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "store.sqlite"))
    monkeypatch.setenv("MOCK_ML_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MOCK_TOIR_URL", "http://127.0.0.1:9")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    import mechanic.app as app_module
    importlib.reload(app_module)
    return TestClient(app_module.app)


def _basic(user, password):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


def test_login_required_except_health(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, STAND_AUTH="on", STAND_USER="jury", STAND_PASSWORD="pw")
    assert c.get("/health").json()["service"] == "digital-mechanic"
    for path in ("/", "/vehicles", "/admin", "/docs", "/openapi.json"):
        r = c.get(path)
        assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Basic"), path
    assert c.get("/vehicles", headers=_basic("jury", "wrong")).status_code == 401
    assert c.get("/vehicles", headers=_basic("other", "pw")).status_code == 401
    assert c.get("/vehicles", headers=_basic("jury", "pw")).status_code == 200


def test_on_without_password_refuses(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, STAND_AUTH="on", STAND_PASSWORD="")
    assert c.get("/vehicles").status_code == 503
    assert c.get("/health").status_code == 200


def test_switch_off_for_the_pitch(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, STAND_AUTH="off", STAND_PASSWORD="pw")
    assert c.get("/vehicles").status_code == 200
    assert c.get("/health").json()["stand_auth"] is False
