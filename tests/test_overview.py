"""B3: the fleet by the latest check — groups, order, reasons (overview.py)."""
from test_rules import VEHICLES, pytestmark  # noqa: F401  (skipped without customer data)
from mechanic.fleet import Fleet
from mechanic.overview import overview


def test_groups_cover_the_fleet_and_order_is_by_urgency():
    f = Fleet(VEHICLES)
    o = overview(f, [])
    assert sum(o["counts"].values()) == len(f.vehicles)
    groups = [r["group"] for r in o["vehicles"]]
    assert groups == sorted(groups, key=["quarantine", "attention", "normal"].index)
    q = [r for r in o["vehicles"] if r["group"] == "quarantine"]
    assert all(r["priority"] == "high" for r in q)
    stops = [r["stop"] for r in q]
    assert stops == sorted(stops, reverse=True)          # a stop order in the manual first


def test_failed_recording_needs_attention_and_ticket_is_shown():
    o = overview(Fleet(VEHICLES), [{"vehicle_id": "B418HK98", "session_id": "S-0009", "ticket_id": "TKT-0007"}])
    by = {r["vehicle_id"]: r for r in o["vehicles"]}
    assert by["P456AT178"]["group"] == "attention" and "повторить запись" in by["P456AT178"]["reason"]
    assert by["B418HK98"]["group"] == "quarantine" and by["B418HK98"]["ticket_id"] == "TKT-0007"
    assert "растёт" in by["B418HK98"]["reason"]
