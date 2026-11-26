"""FR-6 / FR-16: manual pages are served only for the vehicle's own engine."""
import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mechanic.pages import highlight_terms


def test_highlight_terms_keep_numbers_not_noise():
    assert set(highlight_terms(["0,25-0,30"])) == {"0,25", "0.25", "0,30", "0.30"}
    assert highlight_terms(["2", "05", "<script>"]) == []
    assert set(highlight_terms(["120 - 150"])) == {"120", "150"}


@pytest.fixture
def client():
    from mechanic.config import _find_vehicles
    if not _find_vehicles(Path("data")).is_file() or not any(Path("data/manuals").glob("*.pdf")):
        pytest.skip("customer data not present")
    os.environ["DATA_DIR"] = "data"
    import mechanic.app as app_module
    importlib.reload(app_module)
    c = TestClient(app_module.app)
    vehicles = c.get("/vehicles").json()
    vid = next(v["vehicle_id"] for v in vehicles if v["engine_model"] == "ЯМЗ-236М2")
    return c, vid


def test_page_of_own_manual(client):
    c, vid = client
    r = c.get(f"/vehicles/{vid}/manuals/yamz236-re/pages/33.jpg", params={"hl": ["0,25-0,30"]})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content[:2] == b"\xff\xd8" and r.headers["x-page-count"] == "172"
    assert c.get(f"/vehicles/{vid}/manuals/yamz236-re/pages/173.jpg").status_code == 404


def test_other_engine_manual_is_not_served(client):
    c, vid = client
    assert c.get(f"/vehicles/{vid}/manuals/yamz536-re/pages/3.jpg").status_code == 404
    assert c.get(f"/vehicles/{vid}/manuals/yamz536-re.pdf").status_code == 404
    assert c.get("/vehicles/NOPE/manuals/yamz236-re/pages/3.jpg").status_code == 404


def test_pdf_is_served_in_ranges(client):
    c, vid = client
    r = c.get(f"/vehicles/{vid}/manuals/yamz236-re.pdf", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100 and r.content.startswith(b"%PDF")
