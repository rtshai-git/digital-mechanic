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
    assert lines[0] == "Такая неисправность уже была 30.10. Стало хуже: 0,67 → 0,90."


def test_ticket_on_an_earlier_check_of_the_same_type():
    v, h = _v("B418HK98", "S-0009")
    t = [{"ticket_id": "TKT-0001", "session_id": "S-0008", "anomaly_type": "F01", "urgency": "medium"},
         {"ticket_id": "TKT-0002", "session_id": "S-0009", "anomaly_type": "F01", "urgency": "high"}]
    lines = compare(v, h, t)
    assert "По этой неисправности уже была заявка TKT-0001 от 30.10 — а она повторилась. Проверь, сделаны ли " \
           "работы: если сделаны, причина не устранена." in lines
    assert lines[-1] == "По этой проверке уже создана заявка TKT-0002."


def test_first_time_and_first_check():
    v, h = _v("B418HK98", "S-0008")
    assert compare(v, h, [])[0] == "Такая неисправность у машины впервые. Прошлая проверка 15.10 — норма."
    v, h = _v("B418HK98", "S-0007")
    assert compare(v, h, [])[0].startswith("Это первая проверка")


def test_later_tickets_are_not_history():
    v, h = _v("B418HK98", "S-0008")
    assert not any("TKT-0009" in x for x in compare(v, h, [{"ticket_id": "TKT-0009", "session_id": "S-0009",
                                                           "anomaly_type": "F01", "urgency": "high"}]))


def test_no_codes_in_history_lines():
    """Owner 27.11: no S-/F- codes, no English priority, no «тип» in what the mechanic reads."""
    import re
    v, h = _v("B418HK98", "S-0009")
    t = [{"ticket_id": "TKT-0001", "session_id": "S-0008", "anomaly_type": "F01", "urgency": "medium"}]
    text = " ".join(compare(v, h, t))
    assert not re.search(r"\bS-\d|\bF\d|\b(high|medium|low)\b|\bтип", text), text


def test_talks_brief_by_code():
    """#37: earlier chats in a new one — dates, questions, the head of the answer, tickets; and
    whether it was this very check (DeepSeek took the same check for a new recording)."""
    from types import SimpleNamespace
    from mechanic.memory import talks_brief
    v = SimpleNamespace(sessions=[{"session_id": "S-1", "checked_at": "2026-11-19T10:00:00+03:00", "status": "anomaly",
                                   "anomaly_title": "Генератор"}])
    talks = [{"chat_id": "C-1", "session_id": "S-1", "last_at": "2026-11-27T14:33:04+06:00",
              "messages": [{"role": "user", "text": "Ремень свистит, как проверить?"},
                           {"role": "assistant", "text": "Нажми на середину ветви ремня.\n\nДальше…"}],
              "drafts": [{"id": "D-0001", "ticket_id": "TKT-0009", "status": "sent"}]}]
    b = talks_brief(talks, v, "S-1")
    assert "27.11 14:33" in b and "«Ремень свистит, как проверить?»" in b and "Нажми на середину ветви ремня." in b
    assert "та же проверка, что открыта сейчас" in b and "Заявка TKT-0009 отправлена." in b and "S-1" not in b
