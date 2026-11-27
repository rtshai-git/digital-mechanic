"""The admin's «Состояние» block (#27): is every part of the stand working, and if not, what exactly.

Real checks, no imitation: the ML and ToIR mocks' /health, the manuals index and PDFs, the
fleet data, whether the chat store is writable (#29: a read-only database broke POST /chats),
and one one-token call to each connected model, which is the only way to see a spent balance
or a revoked key (#30). Model answers are cached for a couple of minutes: the page may be
reloaded often and each call costs a few tokens.
"""
from __future__ import annotations

import asyncio
import os
import time

import httpx

MODEL_TTL = 120.0
_cache: dict[tuple[str, str], tuple[float, dict]] = {}


def _row(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "ok": ok, "detail": detail}


async def _service(client: httpx.AsyncClient, name: str, url: str) -> dict:
    try:
        r = await client.get(f"{url}/health")
    except httpx.HTTPError as e:
        return _row(name, False, f"не отвечает ({type(e).__name__}) — {url}")
    return _row(name, True) if r.status_code == 200 else _row(name, False, f"ответил HTTP {r.status_code}")


def _model_error(status: int, text: str) -> str:
    low = text.lower()
    if status in (401, 403):
        return "ключ не принят"
    if status == 402 or "credit" in low or "usage limit" in low or "balance" in low or "quota" in low:
        return "кончился баланс или лимит расходов"
    if status == 429:
        return "лимит запросов, повтори позже"
    if status == 404:
        return "модель не найдена у провайдера"
    return f"HTTP {status}: {text[:120]}"


async def _model(client: httpx.AsyncClient, m: dict, default_key: str, default_base: str) -> dict:
    name = f"Модель {m['title']}"
    key = os.environ.get(m.get("key_env", ""), "").strip() or default_key
    if not key:
        return _row(name, False, f"ключ не задан ({m.get('key_env') or 'LLM_API_KEY'})")
    hit = _cache.get((m["provider"], m["model"]))
    if hit and time.monotonic() - hit[0] < MODEL_TTL:
        return hit[1]
    base = (m.get("base_url") or default_base).rstrip("/")
    try:
        if m["provider"] == "anthropic":
            r = await client.post(f"{base or 'https://api.anthropic.com'}/v1/messages",
                                  headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                                  json={"model": m["model"], "max_tokens": 1,
                                        "messages": [{"role": "user", "content": "ok"}]})
        else:
            r = await client.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                  json={"model": m["model"], "max_tokens": 1,
                                        "messages": [{"role": "user", "content": "ok"}]})
        row = _row(name, True) if r.status_code == 200 else _row(name, False, _model_error(r.status_code, r.text))
    except httpx.HTTPError as e:
        row = _row(name, False, f"провайдер не отвечает ({type(e).__name__})")
    _cache[(m["provider"], m["model"])] = (time.monotonic(), row)
    return row


def _store(path) -> dict:
    name = "База чатов и заявок"
    if not path.exists():
        return _row(name, os.access(path.parent, os.W_OK), "" if os.access(path.parent, os.W_OK)
                    else f"нет прав на запись в {path.parent}")
    return _row(name, True) if os.access(path, os.W_OK) else _row(name, False, f"файл только для чтения: {path}")


async def status(settings, models: list[dict], fleet_status: dict, manuals_status: dict) -> list[dict]:
    rows = []
    async with httpx.AsyncClient(timeout=3.0) as client:
        ml, toir = await asyncio.gather(_service(client, "ML-сервис", settings.mock_ml_url),
                                        _service(client, "ТОиР", settings.mock_toir_url))
        rows += [ml, toir]
        idx = (settings.index_dir / "index.sqlite").is_file()
        rows.append(_row("Индекс руководств", idx, "" if idx else f"нет {settings.index_dir / 'index.sqlite'}"))
        rows.append(_row("PDF руководств", manuals_status["status"] == "ok",
                         "" if manuals_status["status"] == "ok" else "нет: " + ", ".join(manuals_status["missing"])))
        rows.append(_row("Данные парка", fleet_status["status"] == "ok",
                         f"{fleet_status.get('vehicles')} машин, {fleet_status.get('sessions')} проверок"
                         if fleet_status["status"] == "ok" else fleet_status["status"]))
        rows.append(_store(settings.store_path))
        async with httpx.AsyncClient(timeout=20.0) as llm:
            rows += await asyncio.gather(*(_model(llm, m, settings.llm_api_key, settings.llm_base_url)
                                           for m in models))
    return rows
