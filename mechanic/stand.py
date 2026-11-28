"""Mode and model of the whole stand (R-15, R-16), switched on /admin, kept in the store.

After a restart the stand starts from the deployment settings (AGENT_MODE, LLM_PROVIDER,
LLM_MODEL): R-16. A choice made on /admin lives in SQLite until the next restart, so every
worker and every new chat sees the same mode and model.
"""
from __future__ import annotations

from dataclasses import dataclass

from .store import Store

MODES = {
    "agent": "агент",
    "pipeline": "pipeline",
}
# Only models that passed the test set (R-16). A model with its own `base_url` / `key_env` is
# reached with them instead of the deployment's LLM_BASE_URL / LLM_API_KEY (#30: the stand moved
# to DeepSeek when the Claude key hit its spend limit).
OPENROUTER = "https://openrouter.ai/api/v1"
MODELS = [
    # access and measured: shown on /admin next to the model (#21) — docs/evaluation.md, agent mode,
    # 46 questions: reference cited, median time, $ per question
    {"provider": "anthropic", "model": "claude-sonnet-5-5", "title": "Claude Sonnet 5.5",
     "key_env": "ANTHROPIC_API_KEY_DIGITAL_MECHANIC", "access": "Anthropic",
     "measured": "55 вопросов: ссылки 47/47, медиана 6,9 с, $0,041 на вопрос"},
    {"provider": "anthropic", "model": "claude-opus-5-5", "title": "Claude Opus 5.5",
     "key_env": "ANTHROPIC_API_KEY_DIGITAL_MECHANIC", "access": "Anthropic",
     "measured": "на наборе не мерили; дороже Sonnet в 2 раза"},
    # #21: Gemini straight from Google through its OpenAI-compatible address — the same adapter
    # as OpenRouter (tool calls and thought signatures pass unchanged), no extra SDK.
    {"provider": "gemini", "model": "gemini-3.8-flash", "title": "Gemini 3.8 Flash",
     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY_DIGITAL_MECHANIC",
     "access": "Google напрямую", "measured": "46 вопросов, до правок 27.11: ссылки 38/38, медиана 25 с, $0,013 на вопрос",
     # R-16: on the stand only a model that passes the scenarios; Gemini reads pages one by one and
     # ran out of steps on S1's ticket (17 calls, 316 s, 27.11) — listed with its numbers, not chosen
     "unavailable": "не проходит С1: на заявке 17 вызовов за 5 мин и предел шагов — не для показа"},
    {"provider": "openai", "model": "deepseek/deepseek-v4.1-flash-1017", "title": "DeepSeek V4.1 Flash",
     "base_url": OPENROUTER, "key_env": "OPENROUTER_API_KEY_DIGITAL_MECHANIC", "access": "OpenRouter",
     "measured": "55 вопросов: ссылки 47/47, медиана 6,6 с, $0,0058 на вопрос"},
]


def model_entry(provider: str, model: str) -> dict | None:
    return next((m for m in MODELS if m["provider"] == provider and m["model"] == model), None)
# Modes stored but not yet answering (none since S11a: pipeline is wired).
NOT_WIRED: set[str] = set()


def model_title(provider: str, model: str) -> str:
    for m in MODELS:
        if m["provider"] == provider and m["model"] == model:
            return m["title"]
    return f"{provider}:{model}" if model else provider


@dataclass(frozen=True)
class StandState:
    mode: str
    provider: str
    model: str
    source: str
    updated_at: str

    def public(self) -> dict:
        return {"mode": self.mode, "mode_title": MODES.get(self.mode, self.mode),
                "mode_wired": self.mode not in NOT_WIRED, "provider": self.provider, "model": self.model,
                "model_title": model_title(self.provider, self.model), "source": self.source,
                "updated_at": self.updated_at}


class Stand:
    def __init__(self, store: Store, mode: str, provider: str, model: str):
        self.store = store
        # The deployment settings win after a restart (R-16).
        mode = mode if mode in MODES else "agent"
        store.set_setting("mode", mode, "env")
        store.set_setting("llm", f"{provider}:{model}", "env")

    def state(self) -> StandState:
        s = self.store.settings()
        provider, _, model = s["llm"]["value"].partition(":")
        latest = max((s["mode"], s["llm"]), key=lambda x: x["updated_at"])
        return StandState(s["mode"]["value"], provider, model, latest["source"], latest["updated_at"])

    def choose(self, mode: str | None = None, model: str | None = None) -> StandState:
        """Admin's choice; raises ValueError for anything outside the lists."""
        # m3: both are checked before either is saved — a bad model does not leave the mode switched
        if mode is not None and mode not in MODES:
            raise ValueError(f"неизвестный режим: {mode}")
        m = None
        if model is not None:
            m = next((m for m in MODELS if m["model"] == model), None)
            if m is None:
                raise ValueError(f"модели {model} нет в списке стенда")
            if m.get("unavailable"):
                raise ValueError(f"{m['title']}: {m['unavailable']}")
        if mode is not None:
            self.store.set_setting("mode", mode, "admin")
        if m is not None:
            self.store.set_setting("llm", f"{m['provider']}:{m['model']}", "admin")
        return self.state()
