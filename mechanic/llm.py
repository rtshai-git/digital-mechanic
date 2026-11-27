"""Model layer (R-6): one tool-calling interface over the providers.

    LLM_PROVIDER=anthropic   Claude through the Anthropic SDK (development, video, main run)
    LLM_PROVIDER=gemini      Gemini through its OpenAI-compatible endpoint
    LLM_PROVIDER=openai      any OpenAI-compatible API: OpenRouter, vLLM, Ollama — the
                             customer's own model inside their network (LLM_BASE_URL)

The agent keeps the conversation in the provider's own format; the adapter builds the
messages, so tool calls and thinking blocks go back exactly as the provider returned them.
No provider-specific feature is needed by the agent: tools are plain JSON-schema functions.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("uvicorn.error")   # the stand journal: time and tokens of each model call (#31)

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "gemini": "gemini-3.8-flash", "openai": ""}


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: dict


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Step:
    text: str                       # text for the mechanic (may be empty when only tools are called)
    calls: list[ToolCall]
    assistant: Any                  # native assistant message to append to the history
    stop: str                       # end | tools | refusal | max_tokens
    usage: dict = field(default_factory=dict)


class LLMError(Exception):
    pass


class Adapter:
    provider = ""

    def user(self, text: str) -> Any: ...

    def assistant_text(self, text: str) -> Any:
        """A plain assistant turn: rebuilding a chat's history from its stored transcript (#11)."""
        return {"role": "assistant", "content": text}

    def tool_results(self, results: list[tuple[str, str, bool]]) -> list[Any]: ...
    async def step(self, system: str, history: list, tools: list[ToolSpec]) -> Step: ...


# --- Anthropic ---------------------------------------------------------------------------

class AnthropicAdapter(Adapter):
    provider = "anthropic"

    def __init__(self, model: str, api_key: str, base_url: str = "", effort: str = "medium"):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.AsyncAnthropic(api_key=api_key or None, base_url=base_url or None)
        self.model = model
        self.effort = effort

    def user(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def tool_results(self, results):
        return [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": cid, "content": content, **({"is_error": True} if err else {})}
            for cid, content, err in results]}]

    def params(self, system, history, tools) -> dict:
        """The request body without the beta fallbacks: also what a Message Batches request carries."""
        p = dict(model=self.model, max_tokens=16000, system=system, messages=history,
                 output_config={"effort": self.effort})
        if tools:
            p["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools]
            # The agent's loop re-reads tools + system + history every step: cache the prefix.
            # A pipeline answer (no tools) is one call: writing it to the cache would cost 1.25x.
            p["cache_control"] = {"type": "ephemeral"}
        return p

    async def step(self, system, history, tools):
        a = self.anthropic
        try:
            r = await self.client.beta.messages.create(
                **self.params(system, history, tools),
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                     # a declined request is retried on a fallback model
            )
        except a.RateLimitError as e:
            raise LLMError("модель перегружена, повторите через минуту") from e
        except a.APIStatusError as e:
            raise LLMError(f"модель ответила ошибкой {e.status_code}") from e
        except a.APIConnectionError as e:
            raise LLMError("нет связи с моделью") from e
        return self.parse(r)

    @staticmethod
    def parse(r) -> Step:
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input or {})) for b in r.content if b.type == "tool_use"]
        stop = {"tool_use": "tools", "refusal": "refusal", "max_tokens": "max_tokens"}.get(r.stop_reason, "end")
        u = r.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0}
        # The whole content goes back, thinking blocks included, unchanged.
        return Step(text, calls, {"role": "assistant", "content": r.content}, stop, usage)


# --- OpenAI-compatible (Gemini, OpenRouter, vLLM, Ollama) --------------------------------

class OpenAIAdapter(Adapter):
    provider = "openai"

    def __init__(self, model: str, api_key: str, base_url: str = ""):
        import openai

        self.openai = openai
        self.client = openai.AsyncOpenAI(api_key=api_key or "none", base_url=base_url or None)
        self.model = model
        # #31: OpenRouter spreads a model over providers of very different and changing speed;
        # «fastest first» cut «Объясни подробнее» on DeepSeek from ~40 s to 6–20 s (pinning one
        # provider did not: its load changes too). Reasoning stays at the model's default: off or
        # capped at 1024 tokens, DeepSeek refused without searching and lost contradictions on
        # the short set (docs/evaluation.md). The price is still a fraction of a cent per call.
        self.extra = {"provider": {"sort": "throughput"}} if "openrouter.ai" in (base_url or "") else {}

    def user(self, text):
        return {"role": "user", "content": text}

    def tool_results(self, results):
        return [{"role": "tool", "tool_call_id": cid, "content": content} for cid, content, _ in results]

    async def step(self, system, history, tools):
        o = self.openai
        t0 = time.monotonic()
        try:
            r = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *history],
                **({"tools": [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                                "parameters": t.schema}} for t in tools]}
                   if tools else {}),
                max_tokens=8000,
                **({"extra_body": self.extra} if self.extra else {}),
            )
        except o.RateLimitError as e:
            raise LLMError("модель перегружена, повторите через минуту") from e
        except o.APIStatusError as e:
            raise LLMError(f"модель ответила ошибкой {e.status_code}") from e
        except o.APIConnectionError as e:
            raise LLMError("нет связи с моделью") from e
        if not r.choices:
            raise LLMError("модель вернула пустой ответ")
        m = r.choices[0].message
        u = r.usage
        rt = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", None) if u else None
        log.info("llm %s via %s: %.1fs, in %s, out %s (reasoning %s)", self.model,
                 (r.model_extra or {}).get("provider", "-"), time.monotonic() - t0,
                 u.prompt_tokens if u else "-", u.completion_tokens if u else "-", rt)
        calls = []
        for tc in m.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_invalid_json": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        assistant = {"role": "assistant", "content": m.content or ""}
        # Gemini 3 through OpenRouter signs its tool calls with reasoning details: they go back
        # unchanged, or the next step is refused for a missing thought signature.
        extra = m.model_extra or {}
        if extra.get("reasoning_details"):
            assistant["reasoning_details"] = extra["reasoning_details"]
        if m.tool_calls:
            # Google's own OpenAI-compatible address signs each tool call in
            # extra_content.google.thought_signature (#21): it goes back unchanged as well.
            assistant["tool_calls"] = [{"id": tc.id, "type": "function",
                                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                                        **({"extra_content": (tc.model_extra or {})["extra_content"]}
                                           if (tc.model_extra or {}).get("extra_content") else {})}
                                       for tc in m.tool_calls]
        finish = r.choices[0].finish_reason
        stop = "tools" if calls else {"length": "max_tokens", "content_filter": "refusal"}.get(finish, "end")
        return Step(m.content or "", calls, assistant, stop, self.usage(r.usage))

    @staticmethod
    def usage(u) -> dict:
        """Tokens as the Anthropic adapter counts them: input without the cached part. OpenRouter
        also says what the call cost (usage.cost, USD): kept as cost_usd, the price it charged."""
        if not u:
            return {}
        details = getattr(u, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        out = {"input": (u.prompt_tokens or 0) - cached, "output": u.completion_tokens or 0,
               "cache_read": cached, "cache_write": 0}
        extra = u.model_extra or {}
        if extra.get("cost") is not None:
            out["cost_usd"] = float(extra["cost"])
        return out

def make_adapter(provider: str, model: str, api_key: str, base_url: str = "") -> Adapter:
    provider = (provider or "anthropic").lower()
    model = model or DEFAULT_MODELS.get(provider, "")
    if provider == "anthropic":
        return AnthropicAdapter(model, api_key, base_url)
    if provider == "gemini":
        a = OpenAIAdapter(model, api_key, base_url or GEMINI_OPENAI_URL)
        a.provider = "gemini"
        return a
    if provider == "openai":
        if not model:
            raise LLMError("LLM_MODEL не задан")
        return OpenAIAdapter(model, api_key, base_url)
    raise LLMError(f"неизвестный LLM_PROVIDER: {provider}")
