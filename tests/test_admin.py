"""The page and the admin page (R-16): password, stand-wide mode and model, only listed models."""
import importlib
import json

import pytest
from fastapi.testclient import TestClient


def _app(tmp_path, monkeypatch, password="s3cret"):
    mock = tmp_path / "mock" / "archive" / "data"
    mock.mkdir(parents=True, exist_ok=True)
    (mock / "vehicles.json").write_text(json.dumps({"vehicles": []}), encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "store.sqlite"))
    monkeypatch.setenv("ADMIN_PASSWORD", password)
    monkeypatch.setenv("AGENT_MODE", "agent")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    import mechanic.app as app_module
    importlib.reload(app_module)
    return app_module, TestClient(app_module.app)


def test_page_is_served(tmp_path, monkeypatch):
    _, c = _app(tmp_path, monkeypatch)
    r = c.get("/")
    assert r.status_code == 200 and "Цифровой механик" in r.text and "/chats/" in r.text


def test_admin_closed_without_password(tmp_path, monkeypatch):
    _, c = _app(tmp_path, monkeypatch)
    r = c.get("/admin")
    assert r.status_code == 401 and 'type="password"' in r.text and "Сохранить" not in r.text
    assert c.get("/admin/state").status_code == 401
    assert c.post("/admin/state", json={"model": "claude-opus-5-5"}).status_code == 401
    c.cookies.set("dm_admin", "forged", path="/admin")
    assert c.get("/admin/state").status_code == 401
    assert c.post("/admin/login", json={"password": "wrong"}).status_code == 401


def test_admin_closed_when_no_password_configured(tmp_path, monkeypatch):
    _, c = _app(tmp_path, monkeypatch, password="")
    assert c.get("/admin").status_code == 503
    assert c.post("/admin/login", json={"password": ""}).status_code == 503
    assert c.get("/admin/state").status_code == 503


def test_admin_switches_the_whole_stand(tmp_path, monkeypatch):
    app_module, c = _app(tmp_path, monkeypatch)
    assert c.get("/stand").json()["model_title"] == "Claude Sonnet 5.5"
    assert c.post("/admin/login", json={"password": "s3cret"}).status_code == 200
    page = c.get("/admin")
    assert page.status_code == 200 and "Сохранить" in page.text
    st = c.get("/admin/state").json()
    assert [m["title"] for m in st["models"]] == ["Claude Sonnet 5.5", "Claude Opus 5.5", "Gemini 3.8 Flash", "DeepSeek V4.1 Flash"]
    r = c.post("/admin/state", json={"mode": "pipeline", "model": "claude-opus-5-5"})
    assert r.status_code == 200
    s = c.get("/stand").json()                                  # any viewer, no cookie needed
    assert s["mode"] == "pipeline" and s["mode_wired"] is True and s["model"] == "claude-opus-5-5"
    assert s["source"] == "admin"
    assert app_module.store().settings()["llm"]["value"] == "anthropic:claude-opus-5-5"
    for bad in ({"model": "gpt-5"}, {"model": "gemini-1.0-pro"}, {"mode": "auto"}):
        assert c.post("/admin/state", json=bad).status_code == 422


def test_agent_follows_the_stand_model(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")
    app_module, c = _app(tmp_path, monkeypatch)
    fake = type("A", (), {"use_adapter": lambda self, a: setattr(self, "llm", a),
                          "use_mode": lambda self, m: setattr(self, "mode", m)})()
    monkeypatch.setattr(app_module, "_agent", lambda: fake)
    app_module.stand().choose(model="claude-opus-5-5", mode="pipeline")
    a = app_module.agent()
    assert a.llm.model == "claude-opus-5-5" and a.mode == "pipeline"


def test_restart_takes_deployment_settings(tmp_path, monkeypatch):
    app_module, _ = _app(tmp_path, monkeypatch)
    app_module.stand().choose(mode="pipeline", model="claude-opus-5-5")
    app_module, c = _app(tmp_path, monkeypatch)                # same store, new process
    s = c.get("/stand").json()
    assert s["mode"] == "agent" and s["model"] == "claude-sonnet-5-5" and s["source"] == "env"


def test_chat_restores_after_reload_and_turn_survives_disconnect(tmp_path, monkeypatch):
    """Chrome on iOS reloads the tab on its own: the turn finishes, GET /chats/{id} rebuilds it."""
    from pathlib import Path
    from mechanic.config import _find_vehicles
    vehicles = _find_vehicles(Path("data"))
    if not (vehicles.is_file() and Path("data/index/index.sqlite").is_file()):
        pytest.skip("data not present")
    import asyncio
    from mechanic.agent import Agent
    from mechanic.fleet import Fleet
    from mechanic.llm import Adapter, Step
    from mechanic.search import Searcher
    from mechanic.store import Store

    class Slow(Adapter):
        def user(self, text):
            return {"role": "user", "content": text}

        def tool_results(self, results):
            return []

        async def step(self, system, history, tools):
            await asyncio.sleep(0.3)
            return Step("Ответ без чисел.", [], {"role": "assistant", "content": "x"}, "end", {})

    app_module, _ = _app(tmp_path, monkeypatch)
    c = TestClient(app_module.app).__enter__()      # one event loop for all requests, like uvicorn
    ag = Agent(Slow(), Fleet(vehicles), Searcher(Path("data/index"), use_vectors=False),
               "http://127.0.0.1:9", "http://127.0.0.1:9", Store(tmp_path / "chat.sqlite"))
    monkeypatch.setattr(app_module, "agent", lambda: ag)
    chat_id = c.post("/chats", json={"vehicle_id": "B418HK98", "session_id": "S-0009"}).json()["chat_id"]

    with c.stream("POST", f"/chats/{chat_id}/messages", json={"action": "explain"}) as r:
        assert r.status_code == 200                 # the page goes away without reading the answer
    for _ in range(50):
        t = c.get(f"/chats/{chat_id}").json()
        if not t["running"]:
            break
        import time
        time.sleep(0.1)
    assert [m["role"] for m in t["messages"]] == ["command", "assistant"]
    assert t["messages"][1]["text"] == "Ответ без чисел."
    assert c.get("/chats/C-9999").status_code == 404
    c.__exit__(None, None, None)


def test_diagnose_button_calls_no_model(tmp_path, monkeypatch):
    """R-19: «Получить результат» — code calls diagnose and shows the card; the model is not called."""
    import asyncio
    from fastapi.testclient import TestClient
    from mechanic.agent import Agent
    from mechanic.fleet import Fleet
    from mechanic.search import Searcher
    from mechanic.store import Store
    from mechanic.config import _find_vehicles
    from pathlib import Path
    if not (_find_vehicles(Path("data")).is_file() and Path("data/index/index.sqlite").is_file()):
        pytest.skip("customer data or index not present")

    class NoModel:
        provider = "x"
        def user(self, text): return {"role": "user", "content": text}
        def tool_results(self, results): return []
        async def step(self, *a): raise AssertionError("the model must not be called")

    app_module, _ = _app(tmp_path, monkeypatch)
    calls = []

    async def fake_diag(self, chat):
        calls.append(chat.session_id)
        from mechanic.rules import evaluate
        v = chat.vehicle
        chat.verdict = evaluate(v.session(chat.session_id), v.engine_model, v.history_until(chat.session_id))
        return "{}", False, [{"type": "verdict", "verdict": chat.verdict.as_dict()}]

    monkeypatch.setattr(Agent, "_t_diagnose", fake_diag)
    c = TestClient(app_module.app).__enter__()
    ag = Agent(NoModel(), Fleet(_find_vehicles(Path("data"))), Searcher(Path("data/index"), use_vectors=False),
               "http://127.0.0.1:9", "http://127.0.0.1:9", Store(tmp_path / "c.sqlite"))
    monkeypatch.setattr(app_module, "agent", lambda: ag)
    chat_id = c.post("/chats", json={"vehicle_id": "B418HK98", "session_id": "S-0009"}).json()["chat_id"]
    lines = c.post(f"/chats/{chat_id}/messages", json={"action": "diagnose"}).text.splitlines()
    import json as _j
    types = [_j.loads(x)["type"] for x in lines if x.strip()]
    assert "verdict" in types and "answer" not in types and "error" not in types and calls == ["S-0009"]
    chat = ag.get_chat(chat_id)
    assert "Код вызвал инструмент diagnose" in chat.history[-1]["content"]
    assert [m["role"] for m in c.get(f"/chats/{chat_id}").json()["messages"]] == ["command"]
    c.__exit__(None, None, None)


def test_model_with_its_own_key_and_address(monkeypatch):
    """#30: a model on the list is reached with its own key and address, not the deployment's."""
    from mechanic import app as appmod
    monkeypatch.setenv("OPENROUTER_API_KEY_DIGITAL_MECHANIC", "or-key")
    appmod._adapters.clear()
    a = appmod._adapter("openai", "deepseek/deepseek-v4.1-flash-1017")
    assert a.client.api_key == "or-key" and str(a.client.base_url).startswith("https://openrouter.ai/api/v1")
    appmod._adapters.clear()


def test_favicon_is_open(tmp_path, monkeypatch):
    """The icon is served without the stand login: browsers fetch it without credentials."""
    from fastapi.testclient import TestClient
    from mechanic.app import StandAuth, app
    for m in app.user_middleware:
        if m.cls is StandAuth:
            assert "/favicon.ico" in StandAuth.OPEN
    r = TestClient(app).get("/favicon.ico")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")


def test_admin_status_names_what_is_broken(tmp_path, monkeypatch):
    """#27: real checks; a stopped ML mock and a spent model balance are named, not hidden."""
    monkeypatch.setenv("MOCK_ML_URL", "http://127.0.0.1:9")          # nothing listens there
    app_module, c = _app(tmp_path, monkeypatch)
    import mechanic.status as st

    async def fake_model(client, m, key, base):
        ok = m["provider"] != "anthropic"
        return st._row(f"Модель {m['title']}", ok, "" if ok else st._model_error(400, "You have reached your usage limits"))
    monkeypatch.setattr(st, "_model", fake_model)
    assert c.get("/admin/status").status_code == 401
    c.post("/admin/login", json={"password": "s3cret"})
    rows = {r["name"]: r for r in c.get("/admin/status").json()["checks"]}
    assert rows["ML-сервис"]["ok"] is False and "не отвечает" in rows["ML-сервис"]["detail"]
    assert rows["База чатов и заявок"]["ok"] is True
    assert rows["Модель Claude Sonnet 5.5"]["detail"] == "кончился баланс или лимит расходов"
    assert rows["Модель DeepSeek V4.1 Flash"]["ok"] is True


def test_mechanic_page_has_no_mode_line(tmp_path, monkeypatch):
    """#27: mode and model only on /admin."""
    _, c = _app(tmp_path, monkeypatch)
    assert "Режим:" not in c.get("/").text


def test_unanswered_questions_reach_the_admin(tmp_path, monkeypatch):
    """#36: a mechanic's question answered «в руководстве этого нет» is listed on /admin; a button's
    command and an ordinary answer are not."""
    from mechanic.refusal import unanswered
    assert unanswered("В руководстве ЗМЗ-5234.10 этого нет. Поставь на дефектовку.")
    assert unanswered("Не нашёл в руководстве ресурса ремня.")
    assert not unanswered("Заявки по этой проверке нет. Зазор 0,25–0,30 мм (РЭ, стр. 31).")
    app_module, c = _app(tmp_path, monkeypatch)
    st = app_module.store()
    st.add_unanswered("C-0001", "B418HK98", "ЯМЗ-236М2", "Какое давление в шинах?", "В руководстве этого нет.")
    assert c.get("/admin/unanswered").status_code == 401
    c.post("/admin/login", json={"password": "s3cret"})
    items = c.get("/admin/unanswered").json()["items"]
    assert items[0]["question"] == "Какое давление в шинах?" and items[0]["engine_model"] == "ЯМЗ-236М2"


def test_a_model_that_fails_the_scenarios_is_listed_not_chosen(tmp_path, monkeypatch):
    """R-16 (#21): Gemini direct ran out of steps on S1's ticket — shown with its numbers, refused."""
    _, c = _app(tmp_path, monkeypatch)
    c.post("/admin/login", json={"password": "s3cret"})
    g = next(m for m in c.get("/admin/state").json()["models"] if m["model"] == "gemini-3.8-flash")
    assert g["unavailable"] and g["access"] == "Google напрямую"
    assert c.post("/admin/state", json={"model": "gemini-3.8-flash"}).status_code == 422


def test_unanswered_skips_a_conditional_clause():
    # m2: «если подтёков нет» after «в руководстве» is a step of an answer, not «the manual has no answer»
    from mechanic.refusal import unanswered, REFUSAL
    assert not unanswered("В руководстве сказано осмотреть соединения, если подтёков нет, проверь фильтр.")
    assert not unanswered("Шаги в руководстве: осмотри соединения — если подтёков нет, проверь фильтр.")
    assert unanswered("В руководствах ЯМЗ-236М2 давления в шинах нет. Смотри документацию на шасси.")
    assert unanswered("Цены на запчасти в руководстве по ремонту ЗМЗ-5234.10 я не вижу, и этой информации у меня нет.")
    assert REFUSAL.search("В руководстве этого нет.")


def test_mode_is_not_switched_when_the_model_is_refused(tmp_path, monkeypatch):
    # m3: mode + an unavailable model → error, and the mode stays as it was
    import pytest
    from mechanic.stand import MODELS
    app_module, _ = _app(tmp_path, monkeypatch)
    off = next(m["model"] for m in MODELS if m.get("unavailable"))
    before = app_module.stand().state().mode
    with pytest.raises(ValueError):
        app_module.stand().choose(mode="pipeline" if before == "agent" else "agent", model=off)
    assert app_module.stand().state().mode == before
