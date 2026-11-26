import json

from fastapi.testclient import TestClient


def test_health_reports_fleet_and_missing_services(tmp_path, monkeypatch):
    mock = tmp_path / "mock" / "archive" / "data"
    mock.mkdir(parents=True)
    (mock / "vehicles.json").write_text(json.dumps({"vehicles": [
        {"vehicle_id": "A1", "sessions": [{"session_id": "S-1"}, {"session_id": "S-2"}]}]}), encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MOCK_ML_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MOCK_TOIR_URL", "http://127.0.0.1:9")

    import importlib
    import mechanic.app as app_module
    importlib.reload(app_module)
    body = TestClient(app_module.app).get("/health").json()

    assert body["service"] == "digital-mechanic"
    assert body["fleet"] == {"status": "ok", "vehicles": 1, "sessions": 2}
    assert body["ml"].startswith("unreachable")
    assert body["manuals"]["status"] == "incomplete"


def test_unknown_engine_gets_no_manuals():
    from mechanic.documents import manuals_for
    assert manuals_for("КАМАЗ-740") == []
    assert [m.manual for m in manuals_for("ЗМЗ-40904.10")] == [m.manual for m in manuals_for("ЗМЗ-40905.10")]


def test_vehicles_endpoints():
    from pathlib import Path

    import pytest
    from mechanic.config import _find_vehicles
    if not _find_vehicles(Path("data")).is_file():
        pytest.skip("customer data not present")
    import importlib, os
    os.environ["DATA_DIR"] = "data"
    import mechanic.app as app_module
    importlib.reload(app_module)
    c = TestClient(app_module.app)
    fleet = c.get("/vehicles").json()
    assert len(fleet) == 50
    v = c.get("/vehicles/B418HK98").json()
    assert v["engine_model"] == "ЯМЗ-236М2" and v["sessions"][0]["session_id"] == "S-0009"
    assert [m["manual"] for m in v["manuals"]] == ["236-3902150-Б РЭ", "236.01.01 РК"]
    assert c.get("/vehicles/NOPE").status_code == 404
