"""Own SQLite store: chats, messages, drafts and tickets (docs/architecture.md, `store`).

The TOiR mock keeps tickets in memory, numbers them from TKT-0001 after a restart and
gives no list (docs/ticket.md, "Своя история заявок"), so the history lives here. A
ticket number alone is therefore not a key: two rows may carry the same TKT-… across
mock restarts; rows are told apart by their own id and time.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY, vehicle_id TEXT NOT NULL, session_id TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS drafts (
    id TEXT PRIMARY KEY, chat_id TEXT NOT NULL, vehicle_id TEXT NOT NULL, session_id TEXT NOT NULL,
    body TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY, ticket_id TEXT NOT NULL, draft_id TEXT NOT NULL, chat_id TEXT NOT NULL,
    vehicle_id TEXT NOT NULL, session_id TEXT NOT NULL, anomaly_type TEXT NOT NULL, urgency TEXT NOT NULL,
    body TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, source TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS unanswered (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, chat_id TEXT NOT NULL, vehicle_id TEXT NOT NULL,
    engine_model TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS tickets_vehicle ON tickets(vehicle_id, session_id);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id);
"""


def now() -> str:
    """ISO time with the offset: the container runs in UTC, the mechanic reads local time."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Store:
    """One connection, serialized by a lock: the API is a single process with few writers."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)
            # Columns added after the first stands went up (#11): the chat must survive a restart.
            for table, col, decl in (("chats", "verdict", "TEXT"), ("drafts", "shown_at", "INTEGER")):
                cols = {r[1] for r in self._db.execute(f"PRAGMA table_info({table})")}
                if col not in cols:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            self._db.commit()

    def _x(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._db:
            return self._db.execute(sql, args)

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    # -- numbering: ids survive our own restart -----------------------------------------------

    def last_number(self, table: str, prefix: str) -> int:
        assert table in ("chats", "drafts")
        rows = self._all(f"SELECT id FROM {table} WHERE id LIKE ?", (prefix + "%",))
        nums = [int(r["id"][len(prefix):]) for r in rows if r["id"][len(prefix):].isdigit()]
        return max(nums, default=0)

    # -- stand settings (R-16): mode and model for the whole stand ------------------------------

    def set_setting(self, key: str, value: str, source: str) -> None:
        self._x("INSERT INTO settings VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                "value = excluded.value, source = excluded.source, updated_at = excluded.updated_at",
                (key, value, source, now()))

    def settings(self) -> dict[str, dict]:
        return {r["key"]: {"value": r["value"], "source": r["source"], "updated_at": r["updated_at"]}
                for r in self._all("SELECT * FROM settings")}

    # -- chats and messages -------------------------------------------------------------------

    def add_chat(self, chat_id: str, vehicle_id: str, session_id: str) -> None:
        self._x("INSERT INTO chats (id, vehicle_id, session_id, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, vehicle_id, session_id, now()))

    def set_verdict(self, chat_id: str, verdict: dict) -> None:
        self._x("UPDATE chats SET verdict = ? WHERE id = ?", (json.dumps(verdict, ensure_ascii=False), chat_id))

    def chat(self, chat_id: str) -> dict | None:
        rows = self._all("SELECT * FROM chats WHERE id = ?", (chat_id,))
        if not rows:
            return None
        r = rows[0]
        r["verdict"] = json.loads(r["verdict"]) if r.get("verdict") else None
        return r

    def drafts(self, chat_id: str) -> list[dict]:
        """Drafts of a chat in creation order, with the ticket each became, if any."""
        out = []
        for r in self._all("SELECT d.*, t.ticket_id FROM drafts d LEFT JOIN tickets t ON t.draft_id = d.id "
                           "WHERE d.chat_id = ? ORDER BY d.id", (chat_id,)):
            r["body"] = json.loads(r["body"])
            out.append(r)
        return out

    def add_message(self, chat_id: str, role: str, text: str) -> None:
        self._x("INSERT INTO messages (chat_id, role, text, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, role, text, now()))

    def messages(self, chat_id: str) -> list[dict]:
        return self._all("SELECT role, text, created_at FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))

    def talks(self, vehicle_id: str, exclude: str | None = None, limit: int = 3) -> list[dict]:
        """#37: the vehicle's latest chats in which the mechanic asked something, newest first:
        {chat_id, session_id, created_at, last_at, messages[{role, text, created_at}], drafts}."""
        rows = self._all(
            "SELECT c.id AS chat_id, c.session_id, c.created_at, MAX(m.created_at) AS last_at FROM chats c "
            "JOIN messages m ON m.chat_id = c.id WHERE c.vehicle_id = ? AND c.id != ? "
            "GROUP BY c.id HAVING SUM(m.role = 'user') > 0 ORDER BY last_at DESC LIMIT ?",
            (vehicle_id, exclude or "", limit))
        for r in rows:
            r["messages"] = self.messages(r["chat_id"])
            r["drafts"] = self.drafts(r["chat_id"])
        return rows

    # -- questions the manuals did not answer (#36) ----------------------------------------------

    def add_unanswered(self, chat_id: str, vehicle_id: str, engine_model: str, question: str, answer: str) -> None:
        self._x("INSERT INTO unanswered (created_at, chat_id, vehicle_id, engine_model, question, answer) "
                "VALUES (?, ?, ?, ?, ?, ?)", (now(), chat_id, vehicle_id, engine_model, question, answer))

    def unanswered(self, limit: int = 200) -> list[dict]:
        return self._all("SELECT * FROM unanswered ORDER BY id DESC LIMIT ?", (limit,))

    # -- drafts -------------------------------------------------------------------------------

    def save_draft(self, draft_id: str, chat_id: str, body: dict, status: str, shown_at: int | None = None) -> None:
        t = now()
        self._x("INSERT INTO drafts (id, chat_id, vehicle_id, session_id, body, status, created_at, updated_at, "
                "shown_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "body = excluded.body, status = excluded.status, updated_at = excluded.updated_at",
                (draft_id, chat_id, body["vehicle_id"], body["session_id"],
                 json.dumps(body, ensure_ascii=False), status, t, t, shown_at))

    # -- tickets ------------------------------------------------------------------------------

    def add_ticket(self, ticket_id: str, draft_id: str, chat_id: str, body: dict) -> dict:
        t = now()
        self._x("INSERT INTO tickets (ticket_id, draft_id, chat_id, vehicle_id, session_id, anomaly_type, "
                "urgency, body, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ticket_id, draft_id, chat_id, body["vehicle_id"], body["session_id"], body["anomaly_type"],
                 body["urgency"], json.dumps(body, ensure_ascii=False), t))
        return {"ticket_id": ticket_id, "vehicle_id": body["vehicle_id"], "session_id": body["session_id"],
                "anomaly_type": body["anomaly_type"], "urgency": body["urgency"], "created_at": t}

    def tickets(self, vehicle_id: str | None = None, session_id: str | None = None,
                full: bool = False) -> list[dict]:
        """Newest first."""
        where, args = [], []
        if vehicle_id:
            where.append("vehicle_id = ?")
            args.append(vehicle_id)
        if session_id:
            where.append("session_id = ?")
            args.append(session_id)
        sql = "SELECT * FROM tickets" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id DESC"
        out = []
        for r in self._all(sql, tuple(args)):
            body = json.loads(r.pop("body"))
            r.pop("id")
            if full:
                r.update({k: body[k] for k in ("conclusion", "operations", "spare_parts", "references")})
                r.update({k: body.get(k) for k in ("proposed_urgency", "proposed_why")})
            out.append(r)
        return out
