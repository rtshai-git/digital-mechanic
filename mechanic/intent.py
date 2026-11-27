"""What the mechanic wants from a typed or spoken message, before the model (owner 27.11).

Gemini Decision 1 picks one of a few fixed intents and gives its probability in ~0.5 s. Two of
them have a code answer: «можно ехать?» — the card's decision (rules.can_go), «покажи результат» —
the verdict card (diagnose by code). Everything else, anything with conditions or details, and
any doubt go to the model as before. No key, an error or a timeout — the model as before: the
router may only save time, never lose a question.
"""
from __future__ import annotations

import logging
import os
import time

import httpx

log = logging.getLogger("uvicorn.error")

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = "gemini-decision-1"
KEY_ENV = "GEMINI_API_KEY_DIGITAL_MECHANIC"
FLOOR = 0.80          # below it the model answers: a wrong shortcut is worse than a slow answer
MAX_LEN = 120         # a long message is a real question
CRITERIA = {
    "can_go": "только спрашивает, можно ли выпускать машину в рейс, на линию или ездить — без условий "
              "и подробностей",
    "diagnose": "просит запустить диагностику, получить или показать результат проверки",
    "order": "просит оформить, составить или отправить заявку на дефектовку или ремонт",
    "question": "любой другой вопрос или просьба: про ремонт, нормативы, причины, процедуры, "
                "а также «можно ли» с условиями — доехать до базы, сколько проехать, на какой скорости",
}


async def classify(text: str, timeout: float = 1.5) -> tuple[str | None, float]:
    """(intent, confidence) or (None, 0) when the router is off, unsure of itself or failed."""
    key = os.environ.get(KEY_ENV, "").strip()
    if not key or os.environ.get("INTENT_ROUTER", "1") == "0" or not text or len(text) > MAX_LEN:
        return None, 0.0
    body = {"model": MODEL, "input": f"Сообщение механика автопарка в чате по одной машине: «{text}»",
            "questions": {"q": {"type": "choice", "instructions": "Что хочет механик?", "criteria": CRITERIA}}}
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(URL, json=body, headers={"x-goog-api-key": key})
        r.raise_for_status()
        a = r.json()["answers"]["q"]
        intent, conf = a["choice"], float(a["confidence"])
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as e:
        log.info("intent: failed (%s), to the model", type(e).__name__)
        return None, 0.0
    log.info("intent %s %.2f in %.2fs", intent, conf, time.monotonic() - t0)
    return (intent, conf) if intent in CRITERIA and conf >= FLOOR else (None, conf)
