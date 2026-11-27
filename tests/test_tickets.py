"""Tickets (docs/ticket.md): checks of the draft and edits, own history, live TOiR mock restart."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from mechanic.config import _find_vehicles
from mechanic.fleet import Fleet
from mechanic.rules import evaluate
from mechanic.store import Store
from mechanic.tickets import DuplicateTicket, TicketError, apply_edits, build, validate

VEHICLES = _find_vehicles(Path("data"))
needs_data = pytest.mark.skipif(not VEHICLES.is_file(), reason="customer data not present")

SEEN = {("yamz236-re", 33), ("yamz236-re", 31)}
REFS = [{"doc": "yamz236-re", "page": 33}, {"doc": "yamz236-re", "page": 31}]
OPS = ["Проверить и отрегулировать тепловые зазоры клапанов"]


@pytest.fixture(scope="module")
def fleet():
    if not VEHICLES.is_file():          # #45: a clean clone has no customer data until fetch_materials
        pytest.skip("customer data not present")
    return Fleet(VEHICLES)


def verdict(fleet, vid="B418HK98", sid="S-0009"):
    v = fleet.get(vid)
    return evaluate(v.session(sid), v.engine_model, v.history_until(sid))


def draft(fleet, **kw):
    args = dict(conclusion="Цокот в клапанном механизме", operations=OPS, spare_parts=[], references=REFS)
    args.update(kw)
    return build(verdict(fleet), "B418HK98", "S-0009", "ЯМЗ-236М2", SEEN, **args)


# -- the draft and the mechanic's edits ---------------------------------------------------------

@needs_data
def test_draft_takes_code_and_priority_from_rules(fleet):
    t = draft(fleet)
    assert t["anomaly_type"] == "F01" and t["urgency"] == verdict(fleet).priority
    assert t["references"][0] == {"manual": "236-3902150-Б РЭ", "pdf_page": 33, "doc": "yamz236-re"}


@needs_data
def test_draft_rejects_foreign_and_unopened_pages_and_empty_operations(fleet):
    with pytest.raises(TicketError) as e:
        draft(fleet, operations=["  "], references=[{"doc": "yamz536-re", "page": 10},
                                                     {"doc": "yamz236-re", "page": 99}])
    msg = str(e.value)
    assert "не руководство двигателя" in msg and "не открывал" in msg and "operations пуст" in msg


@needs_data
def test_draft_refused_without_verdict_or_when_rules_forbid(fleet):
    with pytest.raises(TicketError, match="diagnose"):
        build(None, "B418HK98", "S-0009", "ЯМЗ-236М2", SEEN, "x", OPS, [], REFS)
    v = next(vv for vv in fleet.vehicles.values() for s in vv.sessions if s.get("status") == "normal")
    sid = next(s["session_id"] for s in v.sessions if s.get("status") == "normal")
    with pytest.raises(TicketError, match="не разрешена"):
        build(evaluate(v.session(sid), v.engine_model, v.history_until(sid)), v.vehicle_id, sid,
              v.engine_model, set(), "x", OPS, [], [])


@needs_data
def test_edits_are_checked_again(fleet):
    t = draft(fleet, spare_parts=["Прокладка крышки головки"])
    assert apply_edits(t, {"spare_parts": []})["spare_parts"] == []          # parts may be emptied
    assert apply_edits(t, {"conclusion": " Новый диагноз "})["conclusion"] == "Новый диагноз"
    with pytest.raises(TicketError, match="хотя бы одна работа"):
        apply_edits(t, {"operations": [""]})
    with pytest.raises(TicketError, match="не может быть пустым"):
        apply_edits(t, {"conclusion": ""})
    with pytest.raises(TicketError, match="не редактируются"):
        apply_edits(t, {"anomaly_type": "F02"})
    assert t["spare_parts"] == ["Прокладка крышки головки"]                    # original untouched


def test_mechanic_chooses_the_final_priority(fleet):
    from mechanic.tickets import toir_body
    t = draft(fleet)
    assert (t["urgency"], t["proposed_urgency"]) == ("high", "high") and t["proposed_why"]
    low = apply_edits(t, {"urgency": "low"})
    assert low["urgency"] == "low" and low["proposed_urgency"] == "high"
    assert low["conclusion"].endswith("Приоритет: предложен высокий, механик выбрал низкий.")
    back = apply_edits(low, {"urgency": "high"})                               # back to the proposal
    assert "механик выбрал" not in back["conclusion"]
    with pytest.raises(TicketError, match="low, medium или high"):
        apply_edits(t, {"urgency": "срочно"})
    assert set(toir_body(low)) == {"vehicle_id", "session_id", "anomaly_type", "conclusion", "urgency",
                                   "operations", "spare_parts", "references"}


def test_validate_follows_toir_contract():
    good = {"vehicle_id": "B418HK98", "session_id": "S-0009", "anomaly_type": "F01", "conclusion": "x",
            "urgency": "high", "operations": ["y"], "spare_parts": [],
            "references": [{"manual": "236-3902150-Б РЭ", "pdf_page": 33}]}
    validate(good)
    with pytest.raises(TicketError) as e:
        validate({**good, "anomaly_type": "F15", "urgency": "critical", "references": [{"manual": "m", "pdf_page": 0}]})
    assert "F15" in str(e.value) and "critical" in str(e.value) and "не по схеме" in str(e.value)


# -- own history ----------------------------------------------------------------------------------

def test_store_keeps_tickets_across_reopen_and_repeated_numbers(tmp_path):
    body = {"vehicle_id": "B418HK98", "session_id": "S-0009", "anomaly_type": "F01", "urgency": "high",
            "conclusion": "x", "operations": ["y"], "spare_parts": [], "references": []}
    s = Store(tmp_path / "s.sqlite")
    s.add_chat("C-0007", "B418HK98", "S-0009")
    s.add_ticket("TKT-0001", "D-0003", "C-0007", body)
    s.add_ticket("TKT-0001", "D-0004", "C-0007", body)       # the mock renumbered after a restart
    s2 = Store(tmp_path / "s.sqlite")
    rows = s2.tickets("B418HK98", full=True)
    assert [r["draft_id"] for r in rows] == ["D-0004", "D-0003"] and rows[0]["operations"] == ["y"]
    assert s2.tickets("OTHER") == []
    assert s2.last_number("chats", "C-") == 7


# -- the whole path against the customer's TOiR mock, restarted in between -------------------

MOCK_DIR = VEHICLES.parent.parent if VEHICLES.is_file() else None


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_mock(port):
    env = {**os.environ, "MOCK_DATA_PATH": str(VEHICLES.resolve())}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "mock_toir.app:app", "--port", str(port),
                          "--log-level", "warning"], cwd=MOCK_DIR, env=env)
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                return p
        except httpx.HTTPError:
            time.sleep(0.1)
    p.kill()
    pytest.skip("TOiR mock did not start")


def _agent(store, url, fleet):
    from mechanic.agent import Agent
    from mechanic.llm import Adapter
    return Agent(Adapter(), fleet, None, "http://127.0.0.1:9", url, store)


def _ready_chat(agent, fleet):
    chat = agent.open_chat("B418HK98", "S-0009")
    chat.verdict = verdict(fleet)
    chat.seen |= SEEN
    return chat


def _run(coro):
    return asyncio.run(coro)


@needs_data
@pytest.mark.skipif(MOCK_DIR is None or not (MOCK_DIR / "mock_toir").is_dir(), reason="TOiR mock not present")
def test_ticket_survives_toir_restart(tmp_path, fleet):
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    db = tmp_path / "store.sqlite"
    mock = _start_mock(port)
    try:
        agent = _agent(Store(db), url, fleet)
        chat = _ready_chat(agent, fleet)
        out, err, _ = _run(agent._t_draft_ticket(chat, "Цокот в клапанном механизме", OPS, [], REFS))
        assert not err
        did = json.loads(out)["draft_id"]
        out, err, _ = _run(agent._t_submit_ticket(chat, did))
        assert err and "не подтвердил" in out                                # no confirmation, no ticket
        agent.confirm(chat, did, {"conclusion": "Цокот клапанов, правка механика"})
        out, err, events = _run(agent._t_submit_ticket(chat, did))
        assert not err and json.loads(out)["ticket_id"] == "TKT-0001"
        assert events[0]["type"] == "ticket"
    finally:
        mock.terminate()
        mock.wait()

    mock = _start_mock(port)                                                    # mock forgot everything
    try:
        agent = _agent(Store(db), url, fleet)                                   # and so did our process
        hist = agent.store.tickets("B418HK98", full=True)
        assert len(hist) == 1 and hist[0]["ticket_id"] == "TKT-0001"
        assert hist[0]["conclusion"] == "Цокот клапанов, правка механика"     # what was confirmed is what went
        chat = _ready_chat(agent, fleet)
        assert chat.id == "C-0002"                                              # numbering continues
        out, _, _ = _run(agent._t_check_history(chat))
        assert json.loads(out)["tickets"][0]["ticket_id"] == "TKT-0001"
        out, _, ev = _run(agent._t_draft_ticket(chat, "Повтор", OPS, [], REFS))
        did = json.loads(out)["draft_id"]
        assert did == "D-0002" and "уже есть заявка TKT-0001" in json.loads(out)["note"]
        assert ev[0]["draft"]["existing_tickets"][0]["ticket_id"] == "TKT-0001"
        with pytest.raises(DuplicateTicket):
            agent.confirm(chat, did)
        agent.confirm(chat, did, again=True)                                    # «Создать ещё одну»
        out, err, _ = _run(agent._t_submit_ticket(chat, did))
        assert not err and json.loads(out)["ticket_id"] == "TKT-0001"           # the mock starts over
        assert len(agent.store.tickets("B418HK98", "S-0009")) == 2
    finally:
        mock.terminate()
        mock.wait()


@needs_data
def test_toir_down_keeps_draft(tmp_path, fleet):
    agent = _agent(Store(tmp_path / "s.sqlite"), f"http://127.0.0.1:{_free_port()}", fleet)
    chat = _ready_chat(agent, fleet)
    out, _, _ = _run(agent._t_draft_ticket(chat, "Цокот", OPS, [], REFS))
    did = json.loads(out)["draft_id"]
    agent.confirm(chat, did)
    out, err, events = _run(agent._t_submit_ticket(chat, did))
    assert err and "черновик сохранён" in out and events[0]["type"] == "error"
    assert chat.drafts[did].ticket_id is None and agent.store.tickets() == []


def test_bare_conditional_prefix_is_not_a_part():
    # m4: «При необходимости» alone names no part — dropped; with a part it becomes «Если подтвердится: …»
    from mechanic.tickets import _parts
    assert _parts(["При необходимости", "при износе:", "Прокладка головки", "При необходимости: вкладыши"]) == \
        ["Прокладка головки", "Если подтвердится: вкладыши"]
