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
        self._x("INSERT INTO chats VALUES (?, ?, ?, ?)", (chat_id, vehicle_id, session_id, now()))

    def add_message(self, chat_id: str, role: str, text: str) -> None:
        self._x("INSERT INTO messages (chat_id, role, text, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, role, text, now()))

    def messages(self, chat_id: str) -> list[dict]:
        return self._all("SELECT role, text, created_at FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))

    # -- drafts -------------------------------------------------------------------------------

    def save_draft(self, draft_id: str, chat_id: str, body: dict, status: str) -> None:
        t = now()
        self._x("INSERT INTO drafts VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "body = excluded.body, status = excluded.status, updated_at = excluded.updated_at",
                (draft_id, chat_id, body["vehicle_id"], body["session_id"],
                 json.dumps(body, ensure_ascii=False), status, t, t))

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
            out.append(r)
        return out
