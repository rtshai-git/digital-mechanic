"""The intent router (Gemini Decision 1) before the model: only sure answers take the shortcut."""
import asyncio

import httpx

import mechanic.intent as intent


def _fake(choice, conf, status=200):
    class Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, json, headers):
            assert json["model"] == "gemini-decision-1" and headers["x-goog-api-key"] == "k"
            return httpx.Response(status, json={"answers": {"q": {"choice": choice, "confidence": conf}}},
                                  request=httpx.Request("POST", url))
    return Client


def test_sure_intent_is_taken_unsure_goes_to_the_model(monkeypatch):
    monkeypatch.setenv("INTENT_ROUTER", "1"); monkeypatch.setenv(intent.KEY_ENV, "k")
    monkeypatch.setattr(intent.httpx, "AsyncClient", _fake("can_go", 0.95))
    assert asyncio.run(intent.classify("можно на линию?")) == ("can_go", 0.95)
    monkeypatch.setattr(intent.httpx, "AsyncClient", _fake("can_go", 0.6))
    assert asyncio.run(intent.classify("можно на линию?"))[0] is None
    monkeypatch.setattr(intent.httpx, "AsyncClient", _fake("can_go", 0.99, status=500))
    assert asyncio.run(intent.classify("можно на линию?")) == (None, 0.0)
    assert asyncio.run(intent.classify("x" * 200)) == (None, 0.0)          # a long message is a question


def test_no_key_no_router(monkeypatch):
    monkeypatch.setenv("INTENT_ROUTER", "1"); monkeypatch.delenv(intent.KEY_ENV, raising=False)
    assert asyncio.run(intent.classify("можно ехать?")) == (None, 0.0)
