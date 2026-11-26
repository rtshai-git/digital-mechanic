"""B1: the current check against this vehicle's earlier checks and tickets (memory.py)."""
from mechanic.memory import compare
from test_rules import VEHICLES, pytestmark  # noqa: F401  (skipped without customer data)
from mechanic.fleet import Fleet
from mechanic.rules import evaluate


def _v(vid, sid):
    v = Fleet(VEHICLES).get(vid)
    h = v.history_until(sid)
    return evaluate(v.session(sid), v.engine_model, h), h


def test_repeat_of_the_same_type_with_growth():
    v, h = _v("B418HK98", "S-0009")
    lines = compare(v, h, [])
    assert "Тот же тип уже был: S-0008 от 30.10" in lines[0] and "оценка выросла (0,67 → 0,90)" in lines[0]


def test_ticket_on_an_earlier_check_of_the_same_type():
    v, h = _v("B418HK98", "S-0009")
    t = [{"ticket_id": "TKT-0001", "session_id": "S-0008", "anomaly_type": "F01", "urgency": "medium"},
         {"ticket_id": "TKT-0002", "session_id": "S-0009", "anomaly_type": "F01", "urgency": "high"}]
    lines = compare(v, h, t)
    assert any("уже была заявка TKT-0001" in x and "отклонение повторилось" in x for x in lines)
    assert lines[-1] == "По этой проверке уже создана заявка TKT-0002."


def test_first_time_and_first_check():
    v, h = _v("B418HK98", "S-0008")
    assert "впервые" in compare(v, h, [])[0] and "S-0007 от 15.10 — норма" in compare(v, h, [])[0]
    v, h = _v("B418HK98", "S-0007")
    assert compare(v, h, [])[0].startswith("Это первая проверка")


def test_later_tickets_are_not_history():
    v, h = _v("B418HK98", "S-0008")
    assert not any("TKT-0009" in x for x in compare(v, h, [{"ticket_id": "TKT-0009", "session_id": "S-0009",
                                                           "anomaly_type": "F01", "urgency": "high"}]))
