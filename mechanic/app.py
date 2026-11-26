"""Digital Mechanic API service."""
import json

from functools import lru_cache

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import __version__
from .config import load_settings
from .documents import MANUALS, manual_path, manuals_for
from .fleet import Fleet

settings = load_settings()

app = FastAPI(
    title="Цифровой механик",
    version=__version__,
    description="Агент механика автопарка: результат акустической диагностики → объяснение, "
                "процедуры из руководства этого двигателя со ссылкой на страницу PDF, заявка на дефектовку.",
)


async def _probe(client: httpx.AsyncClient, url: str) -> str:
    try:
        r = await client.get(f"{url}/health")
        return "ok" if r.status_code == 200 else f"http {r.status_code}"
    except httpx.HTTPError as e:
        return f"unreachable: {type(e).__name__}"


def _fleet_status() -> dict:
    try:
        data = json.loads(settings.vehicles_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"status": f"missing: {type(e).__name__}", "path": str(settings.vehicles_path)}
    vehicles = data.get("vehicles", [])
    return {"status": "ok", "vehicles": len(vehicles),
            "sessions": sum(len(v.get("sessions", [])) for v in vehicles)}


def _manuals_status() -> dict:
    missing = [m.filename for m in MANUALS.values() if not manual_path(settings.manuals_dir, m.doc_id).is_file()]
    return {"status": "ok" if not missing else "incomplete", "present": len(MANUALS) - len(missing),
            "missing": missing}


@app.get("/health")
async def health():
    """Liveness and dependencies. Open without login: the reachability guard reads the marker."""
    async with httpx.AsyncClient(timeout=2.0) as client:
        ml = await _probe(client, settings.mock_ml_url)
        toir = await _probe(client, settings.mock_toir_url)
    return {
        "service": "digital-mechanic",
        "version": __version__,
        "ml": ml,
        "toir": toir,
        "fleet": _fleet_status(),
        "manuals": _manuals_status(),
        "index": "ok" if (settings.index_dir / "index.sqlite").is_file() else "missing",
        "llm": {"provider": settings.llm_provider, "model": settings.llm_model,
                "key": bool(settings.llm_api_key)},
    }


@lru_cache(maxsize=1)
def fleet() -> Fleet:
    return Fleet(settings.vehicles_path)


@app.get("/vehicles")
def list_vehicles():
    """The fleet with the status of each vehicle's latest check."""
    return [v.summary() for v in fleet().vehicles.values()]


@lru_cache(maxsize=1)
def store():
    from .store import Store
    return Store(settings.store_path)


@app.get("/vehicles/{vehicle_id}")
def get_vehicle(vehicle_id: str):
    """The vehicle card: its manuals, checks newest first and our history of its tickets (FR-15)."""
    v = fleet().get(vehicle_id)
    if v is None:
        raise HTTPException(404, "машина не найдена")
    return {**v.summary(), "tickets": store().tickets(v.vehicle_id),
            "manuals": [{"doc_id": m.doc_id, "manual": m.manual, "title": m.title} for m in manuals_for(v.engine_model)],
            "sessions": [{k: s.get(k) for k in ("session_id", "checked_at", "status", "anomaly_type",
                                                  "anomaly_title", "anomaly_score", "confidence", "signal_quality")}
                         for s in reversed(v.sessions)]}


@app.get("/tickets")
def list_tickets(vehicle_id: str | None = None, session_id: str | None = None):
    """Tickets sent to TOiR, newest first, with their content: the TOiR mock gives no list."""
    return store().tickets(vehicle_id, session_id, full=True)


# --- the agent -------------------------------------------------------------------------

@lru_cache(maxsize=1)
def agent():
    from .agent import Agent
    from .llm import make_adapter
    from .search import Searcher
    adapter = make_adapter(settings.llm_provider, settings.llm_model, settings.llm_api_key, settings.llm_base_url)
    return Agent(adapter, fleet(), Searcher(settings.index_dir), settings.mock_ml_url, settings.mock_toir_url,
                 store())


class ChatOpen(BaseModel):
    vehicle_id: str
    session_id: str | None = None


class ChatMessage(BaseModel):
    message: str | None = None
    action: str | None = None      # "diagnose" — the button «Получить результат диагностики»


class DraftConfirm(BaseModel):
    edits: dict | None = None      # conclusion, operations, spare_parts as the mechanic edited them
    again: bool = False            # «Создать ещё одну»: this check already has a ticket


def _ndjson(events):
    async def gen():
        async for ev in events:
            yield json.dumps(ev, ensure_ascii=False) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


def _chat(chat_id: str):
    chat = agent().chats.get(chat_id)
    if chat is None:
        raise HTTPException(404, "чат не найден")
    return chat


@app.post("/chats")
def open_chat(body: ChatOpen):
    try:
        chat = agent().open_chat(body.vehicle_id, body.session_id)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    v = chat.vehicle
    return {"chat_id": chat.id, "vehicle_id": v.vehicle_id, "session_id": chat.session_id,
            "engine_model": v.engine_model}


@app.post("/chats/{chat_id}/messages")
async def chat_message(chat_id: str, body: ChatMessage):
    """The agent's answer as a stream of JSON lines: status, verdict, draft, ticket, answer, error."""
    chat = _chat(chat_id)
    if body.action == "diagnose":
        text = f"Получи результат проверки {chat.session_id} и объясни его."
    elif body.message and body.message.strip():
        text = body.message.strip()[:2000]
    else:
        raise HTTPException(422, "нужно сообщение или action")
    return _ndjson(agent().send(chat, text))


@app.post("/chats/{chat_id}/drafts/{draft_id}/confirm")
async def confirm_draft(chat_id: str, draft_id: str, body: DraftConfirm):
    """The mechanic pressed «Отправить»: the draft is confirmed, the agent then submits it."""
    from .tickets import DuplicateTicket, TicketError
    chat = _chat(chat_id)
    try:
        agent().confirm(chat, draft_id, body.edits, body.again)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except DuplicateTicket as e:
        raise HTTPException(409, {"message": f"Заявка {e.existing[0]['ticket_id']} уже создана по этой проверке",
                                  "tickets": e.existing}) from e
    except TicketError as e:
        raise HTTPException(422, str(e)) from e
    return _ndjson(agent().send(chat, f"Механик нажал «Отправить» под черновиком {draft_id}."))
