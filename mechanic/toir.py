"""Client of the customer's TOiR system: POST {MOCK_TOIR_URL}/tickets (TZ v6, section 5)."""
from __future__ import annotations

import httpx


class ToirError(Exception):
    def __init__(self, message: str, status: int | None = None, detail=None):
        super().__init__(message)
        self.status = status
        self.detail = detail


async def create_ticket(base_url: str, ticket: dict, *, timeout: float = 15.0) -> dict:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{base_url}/tickets", json=ticket)
    except httpx.HTTPError as e:
        raise ToirError(f"ТОиР не ответил: {type(e).__name__}") from e
    if r.status_code == 201:
        return r.json()
    try:
        detail = r.json()
    except ValueError:
        detail = r.text
    msg = {404: "ТОиР не знает эту машину или проверку", 422: "ТОиР не принял заявку: не по схеме",
           418: "ТОиР не принял заявку: прежняя схема полей"}.get(r.status_code, f"ТОиР ответил {r.status_code}")
    raise ToirError(msg, r.status_code, detail)
