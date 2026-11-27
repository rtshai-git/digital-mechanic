"""Digital Mechanic API service and its page."""
import asyncio
import base64
import hashlib
import hmac
import json
import os
from functools import lru_cache
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import __version__
from .config import load_settings
from .documents import MANUALS, manual_path, manuals_for
from .fleet import Fleet
from .llm import DEFAULT_MODELS

settings = load_settings()
WEB = Path(__file__).parent / "web"

app = FastAPI(
    title="Цифровой механик",
    version=__version__,
    description="Агент механика автопарка: результат акустической диагностики → объяснение, "
                "процедуры из руководства этого двигателя со ссылкой на страницу PDF, заявка на дефектовку.",
)


class StandAuth:
    """R-11: HTTP Basic on everything but /health (the reachability guard reads it).

    Pure ASGI, so the event streams of the chat pass through untouched. The browser asks for
    the login itself and resends it with every request of the page, phones included."""

    OPEN = ("/health", "/favicon.ico", "/favicon.svg")   # browsers fetch the icon without the login

    def __init__(self, app, user: str, password: str, enabled: bool):
        self.app, self.enabled = app, enabled
        self.expected = (base64.b64encode(f"{user}:{password}".encode()).decode() if password else "")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.enabled or scope["path"] in self.OPEN:
            return await self.app(scope, receive, send)
        if not self.expected:
            return await self._reply(send, 503, "вход на стенд не настроен: задайте STAND_PASSWORD "
                                                "или выключите вход STAND_AUTH=off")
        header = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        scheme, _, given = header.partition(" ")
        if scheme.lower() == "basic" and hmac.compare_digest(given.strip().encode(), self.expected.encode()):
            return await self.app(scope, receive, send)
        if header:
            await asyncio.sleep(1.0)            # slows down guessing
        await self._reply(send, 401, "нужен вход на стенд", [(b"www-authenticate",
                                                                 b'Basic realm="digital-mechanic", charset="UTF-8"')])

    @staticmethod
    async def _reply(send, status: int, text: str, extra=()):
        body = text.encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                                (b"content-length", str(len(body)).encode()), *extra]})
        await send({"type": "http.response.body", "body": body})


app.add_middleware(StandAuth, user=settings.stand_user, password=settings.stand_password,
                   enabled=settings.stand_auth)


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


# Own mark (the page's logo: a pulse line inside a ring), not the customer's.
FAVICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#00e5ff"/>'
           '<g fill="none" stroke="#001014" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">'
           '<circle cx="16" cy="16" r="10.5"/><path d="M9.5 16h3l1.8-4.2 3 8.4 1.8-4.2h3.4"/></g></svg>')


@app.get("/favicon.ico", include_in_schema=False)
@app.get("/favicon.svg", include_in_schema=False)
def favicon():
    return Response(FAVICON, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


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
        "stand_auth": settings.stand_auth,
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


@app.get("/fleet")
def fleet_overview():
    """B3, the chief mechanic: the fleet grouped by the rules over each vehicle's latest check."""
    from .overview import overview
    return overview(fleet(), store().tickets(full=True))


@app.get("/vehicles/{vehicle_id}")
def get_vehicle(vehicle_id: str):
    """The vehicle card: its manuals, checks newest first and our history of its tickets (FR-15)."""
    v = fleet().get(vehicle_id)
    if v is None:
        raise HTTPException(404, "машина не найдена")
    last = store().talks(v.vehicle_id, limit=1)
    return {**v.summary(), "tickets": store().tickets(v.vehicle_id, full=True),
            # #37: «Продолжить разговор от …» — the latest chat in which the mechanic asked something
            "last_talk": {"chat_id": last[0]["chat_id"], "session_id": last[0]["session_id"],
                          "at": last[0]["last_at"],
                          "asked": sum(1 for m in last[0]["messages"] if m["role"] == "user")} if last else None,
            "manuals": [{"doc_id": m.doc_id, "manual": m.manual, "title": m.title, "pages": m.pages}
                        for m in manuals_for(v.engine_model)],
            "sessions": [{k: s.get(k) for k in ("session_id", "checked_at", "status", "anomaly_type",
                                                  "anomaly_title", "anomaly_score", "confidence", "signal_quality")}
                         for s in reversed(v.sessions)]}


@app.get("/tickets")
def list_tickets(vehicle_id: str | None = None, session_id: str | None = None):
    """Tickets sent to TOiR, newest first, with their content: the TOiR mock gives no list."""
    return store().tickets(vehicle_id, session_id, full=True)


# --- manual pages (FR-6, FR-16) ----------------------------------------------------------
# Only the manuals of this vehicle's engine: a link cannot open another engine's manual,
# just as search cannot cite it (NFR-4). The stand login covers these like the rest.

def _vehicle_manual(vehicle_id: str, doc_id: str) -> Path:
    v = fleet().get(vehicle_id)
    if v is None:
        raise HTTPException(404, "машина не найдена")
    if doc_id not in {m.doc_id for m in manuals_for(v.engine_model)}:
        raise HTTPException(404, "у двигателя этой машины нет такого руководства")
    path = manual_path(settings.manuals_dir, doc_id)
    if not path.is_file():
        raise HTTPException(404, "файл руководства не подключён (MANUALS_DIR)")
    return path


@app.get("/vehicles/{vehicle_id}/manuals/{doc_id}/pages/{page}.jpg")
def manual_page(vehicle_id: str, doc_id: str, page: int, hl: list[str] = Query(default=[])):
    """FR-6: PDF page `page` (the number in a reference) as an image; `hl` — numbers to mark on it."""
    from . import pages
    path = _vehicle_manual(vehicle_id, doc_id)
    total = pages.page_count(path)
    if not 1 <= page <= total:
        raise HTTPException(404, f"в документе страницы 1–{total}")
    body = pages.render(path, page, pages.highlight_terms(hl))
    return Response(body, media_type="image/jpeg", headers={
        "Cache-Control": "private, max-age=86400", "X-Page-Count": str(total)})


@app.get("/vehicles/{vehicle_id}/manuals/{doc_id}.pdf")
def manual_pdf(vehicle_id: str, doc_id: str):
    """FR-16: the whole manual for the in-app viewer; Range requests, so a phone loads only what it shows."""
    path = _vehicle_manual(vehicle_id, doc_id)
    return FileResponse(path, media_type="application/pdf", content_disposition_type="inline",
                        filename=f"{doc_id}.pdf", headers={"Cache-Control": "private, max-age=86400"})


# --- the agent -------------------------------------------------------------------------

@lru_cache(maxsize=1)
def stand():
    from .stand import Stand
    provider = (settings.llm_provider or "anthropic").lower()
    return Stand(store(), settings.agent_mode, provider, settings.llm_model or DEFAULT_MODELS.get(provider, ""))


_adapters: dict = {}


def _adapter(provider: str, model: str):
    """One client per model; a model chosen on /admin shares the deployment's key and address."""
    from .llm import make_adapter
    from .stand import model_entry
    key = (provider, model)
    if key not in _adapters:
        m = model_entry(provider, model) or {}
        api_key = os.environ.get(m.get("key_env", ""), "").strip() or settings.llm_api_key
        base_url = m.get("base_url", settings.llm_base_url)
        _adapters[key] = make_adapter(provider, model, api_key, base_url)
    return _adapters[key]


@lru_cache(maxsize=1)
def _agent():
    from .agent import Agent
    from .search import Searcher
    s = stand().state()
    return Agent(_adapter(s.provider, s.model), fleet(), Searcher(settings.index_dir), settings.mock_ml_url,
                 settings.mock_toir_url, store())


def agent():
    """The agent on the stand's current mode and model: a switch on /admin applies to the next turn."""
    a = _agent()
    s = stand().state()
    a.use_adapter(_adapter(s.provider, s.model))
    a.use_mode(s.mode)
    return a


@app.get("/stand")
def stand_state():
    """Mode and model of the stand, for the page header."""
    return stand().state().public()


class ChatOpen(BaseModel):
    vehicle_id: str
    session_id: str | None = None


class ChatMessage(BaseModel):
    message: str | None = None
    button: bool = False           # a quick chip, not typed words: no intent router (m1)
    action: str | None = None      # "diagnose" — «Получить результат диагностики» (code, R-19); "explain" — «Объяснить подробнее»; "can_go" — «Можно ехать?» by code


class DraftConfirm(BaseModel):
    edits: dict | None = None      # conclusion, operations, spare_parts as the mechanic edited them
    again: bool = False            # «Создать ещё одну»: this check already has a ticket


_turns: set = set()


def _detached(chat, events):
    """Stream the agent's turn, but run it to the end even if the page goes away.

    A phone browser may drop the connection mid-answer (Chrome on iOS reloads the tab on
    its own): the turn still finishes, the draft and the answer land in the chat, and the
    reloaded page picks them up from GET /chats/{id}.
    """
    if chat.running:
        raise HTTPException(409, "агент ещё отвечает на предыдущее сообщение")
    chat.running = True
    q: asyncio.Queue = asyncio.Queue()

    async def run():
        try:
            async for ev in events:
                q.put_nowait(ev)
        except Exception as e:                       # noqa: BLE001 — reported to the page, not lost
            q.put_nowait({"type": "error", "text": f"Сбой агента: {type(e).__name__}. Повтори сообщение."})
        finally:
            chat.running = False
            q.put_nowait(None)

    task = asyncio.create_task(run())
    _turns.add(task)
    task.add_done_callback(_turns.discard)

    async def gen():
        while (ev := await q.get()) is not None:
            yield json.dumps(ev, ensure_ascii=False) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


def _chat(chat_id: str):
    chat = agent().get_chat(chat_id)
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
        # R-19: the card by code, no model; the model comes with «Объяснить подробнее», a question or a ticket
        return _detached(chat, agent().show_verdict(chat))
    if body.action == "can_go":
        # #34 №5: the card's decision in words, at once, no model
        return _detached(chat, agent().can_go(chat, (body.message or "Можно ехать?").strip()[:200]))
    if body.action == "explain":
        text = f"Получи результат проверки {chat.session_id} и объясни его подробнее."
    elif body.message and body.message.strip():
        text = body.message.strip()[:2000]
        if chat.running:   # m1: before the router, so a busy chat does not wait for Gemini first
            raise HTTPException(409, "агент ещё отвечает на предыдущее сообщение")
        if body.button:    # a chip's text is known: the router has nothing to recognise
            return _detached(chat, agent().send(chat, text, "user"))
        # owner 27.11: a typed or spoken «можно ехать?» / «покажи результат» gets the code answer
        # at once (Gemini Decision 1 picks the intent); anything else or any doubt — the model
        from .intent import classify
        intent, _ = await classify(text)
        if intent == "can_go":
            return _detached(chat, agent().can_go(chat, text))
        if intent == "diagnose":
            return _detached(chat, agent().show_verdict(chat, asked=text))
    else:
        raise HTTPException(422, "нужно сообщение или action")
    return _detached(chat, agent().send(chat, text, "command" if body.action else "user"))


@app.get("/chats/{chat_id}")
def get_chat(chat_id: str):
    """The chat as it stands: verdict, messages, drafts and tickets — the page restores itself
    from it after the tab is reloaded (Chrome on iOS reloads it on its own)."""
    return agent().transcript(_chat(chat_id))


@app.post("/chats/{chat_id}/drafts/{draft_id}/confirm")
async def confirm_draft(chat_id: str, draft_id: str, body: DraftConfirm):
    """The mechanic pressed «Отправить»: the draft is confirmed, the agent then submits it."""
    from .tickets import DuplicateTicket, TicketError
    chat = _chat(chat_id)
    if chat.running:
        raise HTTPException(409, "агент ещё отвечает на предыдущее сообщение")
    try:
        agent().confirm(chat, draft_id, body.edits, body.again)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from e
    except DuplicateTicket as e:
        raise HTTPException(409, {"message": f"Заявка {e.existing[0]['ticket_id']} уже создана по этой проверке",
                                  "tickets": e.existing}) from e
    except TicketError as e:
        raise HTTPException(422, str(e)) from e
    return _detached(chat, agent().send(chat, f"Механик нажал «Отправить» под черновиком {draft_id}.", "command"))


# --- the page and the admin page (R-16) ---------------------------------------------------------

@app.get("/", include_in_schema=False)
def page():
    return FileResponse(WEB / "index.html", media_type="text/html; charset=utf-8")


@app.post("/client-log", include_in_schema=False)
async def client_log(request: Request):
    """Breadcrumbs of a page that crashed or reloaded on a phone: into the service log, capped."""
    import logging
    body = (await request.body())[:8000].decode("utf-8", "replace")
    logging.getLogger("uvicorn.error").warning("client-log %s", body)
    return {"ok": True}


ADMIN_COOKIE = "dm_admin"


def _admin_token() -> str:
    return hmac.new(settings.admin_password.encode(), b"digital-mechanic-admin-v1", hashlib.sha256).hexdigest()


def _is_admin(request: Request) -> bool:
    if not settings.admin_password:
        return False
    return hmac.compare_digest(request.cookies.get(ADMIN_COOKIE, ""), _admin_token())


def _require_admin(request: Request) -> None:
    if not settings.admin_password:
        raise HTTPException(503, "страница администратора закрыта: ADMIN_PASSWORD не задан")
    if not _is_admin(request):
        raise HTTPException(401, "нужен пароль администратора")


@app.get("/admin", include_in_schema=False)
def admin_page(request: Request):
    """Without the admin cookie only the password form is served, with 401."""
    if _is_admin(request):
        return FileResponse(WEB / "admin.html", media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-store"})
    status = 401 if settings.admin_password else 503
    return HTMLResponse((WEB / "admin-login.html").read_text(encoding="utf-8"), status_code=status,
                        headers={"Cache-Control": "no-store"})


class AdminLogin(BaseModel):
    password: str


@app.post("/admin/login", include_in_schema=False)
async def admin_login(body: AdminLogin, request: Request):
    if not settings.admin_password:
        raise HTTPException(503, "страница администратора закрыта: ADMIN_PASSWORD не задан")
    if not hmac.compare_digest(body.password.encode(), settings.admin_password.encode()):
        await asyncio.sleep(1.0)            # slows down guessing
        raise HTTPException(401, "неверный пароль")
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    r = JSONResponse({"ok": True})
    r.set_cookie(ADMIN_COOKIE, _admin_token(), max_age=7 * 24 * 3600, httponly=True, samesite="strict",
                 secure=secure, path="/admin")
    return r


@app.post("/admin/logout", include_in_schema=False)
def admin_logout():
    r = JSONResponse({"ok": True})
    r.delete_cookie(ADMIN_COOKIE, path="/admin")
    return r


class AdminChoice(BaseModel):
    mode: str | None = None
    model: str | None = None


@app.get("/admin/state", include_in_schema=False)
def admin_state(request: Request):
    from .stand import MODELS, MODES, NOT_WIRED
    _require_admin(request)
    return {"state": stand().state().public(),
            "modes": [{"id": k, "title": v, "wired": k not in NOT_WIRED} for k, v in MODES.items()],
            "models": MODELS}


@app.get("/admin/unanswered", include_in_schema=False)
def admin_unanswered(request: Request):
    """#36: questions the manuals did not answer — for the admin to fix the base or ask the authors."""
    _require_admin(request)
    return {"items": store().unanswered()}


@app.get("/admin/status", include_in_schema=False)
async def admin_status(request: Request):
    """#27: every part of the stand — working, or what exactly is wrong."""
    from .stand import MODELS
    from .status import status
    _require_admin(request)
    return {"checks": await status(settings, MODELS, _fleet_status(), _manuals_status())}


@app.post("/admin/state", include_in_schema=False)
def admin_choose(body: AdminChoice, request: Request):
    _require_admin(request)
    try:
        return stand().choose(body.mode, body.model).public()
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
