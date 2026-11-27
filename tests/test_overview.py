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


def test_chief_mechanic_queue_stats_and_parts():
    """#26: tickets by priority as the shop's queue, faults by type and engine, parts summed."""
    t = [{"vehicle_id": "B418HK98", "session_id": "S-0008", "ticket_id": "TKT-0001", "urgency": "medium",
          "created_at": "2026-11-27T10:00", "anomaly_type": "F01", "operations": ["a", "b"],
          "spare_parts": ["Прокладка  крышки", "Шайба"]},
         {"vehicle_id": "B418HK98", "session_id": "S-0009", "ticket_id": "TKT-0002", "urgency": "high",
          "created_at": "2026-11-27T11:00", "anomaly_type": "F01", "operations": ["a"],
          "spare_parts": ["прокладка крышки"]}]
    o = overview(Fleet(VEHICLES), t)
    assert [x["ticket_id"] for x in o["queue"]["high"]] == ["TKT-0002"]
    med = o["queue"]["medium"][0]
    assert med["operations"] == 2 and "после неё проверка" in med["status"]     # S-0009 came after S-0008
    assert o["queue"]["high"][0]["status"] == "передана в ТОиР"                  # nothing after the latest check
    assert o["parts"][0] == {"part": "Прокладка крышки", "conditional": False, "count": 2, "tickets": ["TKT-0001", "TKT-0002"]}
    st = o["stats"]
    assert sum(e["vehicles"] for e in st["by_engine"]) == sum(o["counts"].values())
    anomalies = [r for r in o["vehicles"] if r["last_status"] == "anomaly"]
    assert 0 < sum(e["count"] for e in st["by_type"]) <= len(anomalies)


def test_parts_if_confirmed_apart():
    """#34 №10: «если подтвердится» parts are normalised and summed apart from the sure ones."""
    from mechanic.overview import _parts
    from mechanic.tickets import _conditional
    assert _conditional("при износе: ремень привода") == "Если подтвердится: ремень привода"
    assert _conditional("Ремень привода") == "Ремень привода"
    ps = _parts([{"ticket_id": "T1", "spare_parts": ["Ремень", "Если подтвердится: муфта"]},
                 {"ticket_id": "T2", "spare_parts": ["ремень", "Если подтвердится: Муфта"]}])
    assert [(p["part"], p["conditional"], p["count"]) for p in ps] == [("Ремень", False, 2), ("муфта", True, 2)]
