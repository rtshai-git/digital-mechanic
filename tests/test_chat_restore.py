"""#11: a chat link keeps working after the service restarts (the chat comes back from the store)."""
import sqlite3
from pathlib import Path

import pytest

from mechanic.agent import Agent
from mechanic.config import _find_vehicles
from mechanic.fleet import Fleet
from mechanic.llm import AnthropicAdapter
from mechanic.rules import evaluate
from mechanic.store import Store
from mechanic.tickets import Draft, build

VEHICLES = _find_vehicles(Path("data"))
needs_data = pytest.mark.skipif(not VEHICLES.is_file(), reason="customer data not present")


class Plain(AnthropicAdapter):
    def __init__(self):            # no client: history building only
        pass


def agent(path, fleet):
    return Agent(Plain(), fleet, None, "http://127.0.0.1:9", "http://127.0.0.1:9", Store(path))


@needs_data
def test_chat_comes_back_after_restart(tmp_path):
    fleet = Fleet(VEHICLES)
    db = tmp_path / "s.sqlite"
    a = agent(db, fleet)
    chat = a.open_chat("B418HK98", "S-0009")
    v = fleet.get("B418HK98")
    chat.verdict = evaluate(v.session("S-0009"), v.engine_model, v.history_until("S-0009"))
    a.store.set_verdict(chat.id, chat.verdict.as_dict())
    a.store.add_message(chat.id, "command", "Получить результат диагностики")
    a.store.add_message(chat.id, "assistant", "Отклонение F01, зазоры 0,25-0,30 мм (236-3902150-Б РЭ, стр. 33).")
    a.store.add_message(chat.id, "user", "Оформи заявку")
    ticket = build(chat.verdict, "B418HK98", "S-0009", "ЯМЗ-236М2", {("yamz236-re", 33)},
                   "Цокот клапанов", ["Отрегулировать зазоры"], [], [{"doc": "yamz236-re", "page": 33}])
    a.store.save_draft("D-0001", chat.id, ticket, "shown", 2)
    a.store.add_message(chat.id, "assistant", "Черновик готов.")
    a.store.add_message(chat.id, "user", "да")       # turn cut by the restart: no answer stored

    b = agent(db, fleet)                              # the service restarted
    assert b.get_chat("C-9999") is None
    r = b.get_chat(chat.id)
    assert r is not None and r.vehicle.vehicle_id == "B418HK98" and r.session_id == "S-0009"
    assert r.verdict.anomaly_type == chat.verdict.anomaly_type and r.verdict.priority == chat.verdict.priority
    roles = [m["role"] for m in r.history]
    assert roles[0] == "user" and all(x != y for x, y in zip(roles, roles[1:])) and roles[-1] == "assistant"
    assert r.user_turns == 3
    d = r.drafts["D-0001"]
    assert d.shown_at == 2 and not d.confirmed and d.ticket["references"][0]["pdf_page"] == 33
    assert ("yamz236-re", 33) in r.seen
    t = b.transcript(r)
    assert t["verdict"]["anomaly_type"] == "F01" and len(t["messages"]) == 5 and t["drafts"][0]["status"] == "shown"
    assert b.get_chat(chat.id) is r                   # kept in memory from now on
    assert next(b._ids) == 2                          # numbering continues


def test_store_from_before_11_gets_new_columns(tmp_path):
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.executescript("""
CREATE TABLE chats (id TEXT PRIMARY KEY, vehicle_id TEXT NOT NULL, session_id TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE drafts (id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, vehicle_id TEXT NOT NULL, session_id TEXT NOT NULL,
    body TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
INSERT INTO chats VALUES ('C-0001', 'B418HK98', 'S-0009', '2026-11-26T10:00:00+06:00');
""")
    con.commit(); con.close()
    s = Store(db)
    assert s.chat("C-0001")["verdict"] is None
    s.set_verdict("C-0001", {"branch": "normal"})
    assert s.chat("C-0001")["verdict"] == {"branch": "normal"}
    Store(db)                                         # second open: no duplicate ALTER


@needs_data
def test_typed_show_result_is_kept_and_answered(tmp_path):
    # #43: «покажи результат» typed and routed to diagnose: the words stay, an answer comes, turns match a restart
    import asyncio
    fleet = Fleet(VEHICLES)
    db = tmp_path / "s.sqlite"
    a = agent(db, fleet)
    chat = a.open_chat("B418HK98", "S-0009")
    v = fleet.get("B418HK98")

    async def diag(c):
        c.verdict = evaluate(v.session("S-0009"), v.engine_model, v.history_until("S-0009"))
        return "{}", False, [{"type": "verdict", "verdict": c.verdict.as_dict()}]
    a._t_diagnose = diag

    async def run():
        return [e async for e in a.show_verdict(chat, asked="покажи результат")]
    evs = asyncio.run(run())
    assert [e["type"] for e in evs] == ["status", "verdict", "answer"]
    assert [m["role"] for m in a.store.messages(chat.id)] == ["user", "command", "assistant"]
    assert a.store.messages(chat.id)[0]["text"] == "покажи результат"
    r = agent(db, fleet).get_chat(chat.id)
    assert r.user_turns == chat.user_turns == 2


@needs_data
def test_recall_note_counts_as_a_turn(tmp_path):
    # #44: a chat opened with the #37 recall note counts the same turns live and after a restart
    fleet = Fleet(VEHICLES)
    db = tmp_path / "s.sqlite"
    a = agent(db, fleet)
    first = a.open_chat("B418HK98", "S-0009")
    a.store.add_message(first.id, "user", "Какой зазор клапанов?")
    a.store.add_message(first.id, "assistant", "0,25-0,30 мм.")
    a.recall = True
    chat = a.open_chat("B418HK98", "S-0009")
    assert [m["role"] for m in a.store.messages(chat.id)] == ["command"]
    assert chat.user_turns == agent(db, fleet).get_chat(chat.id).user_turns == 1
