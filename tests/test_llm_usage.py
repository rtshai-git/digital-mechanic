"""OpenAI-compatible adapter: tokens counted like the Anthropic adapter, OpenRouter's own cost kept."""
from types import SimpleNamespace as NS

from mechanic.llm import OpenAIAdapter


def usage(**kw):
    extra = kw.pop("extra", {})
    u = NS(**kw)
    u.model_extra = extra
    return u


def test_cached_tokens_split_from_input_and_cost_kept():
    u = usage(prompt_tokens=1000, completion_tokens=50, prompt_tokens_details=NS(cached_tokens=600),
              extra={"cost": 0.0012})
    assert OpenAIAdapter.usage(u) == {"input": 400, "output": 50, "cache_read": 600, "cache_write": 0,
                                      "cost_usd": 0.0012}


def test_plain_openai_usage_without_details_or_cost():
    u = usage(prompt_tokens=10, completion_tokens=2, prompt_tokens_details=None)
    assert OpenAIAdapter.usage(u) == {"input": 10, "output": 2, "cache_read": 0, "cache_write": 0}
    assert OpenAIAdapter.usage(None) == {}
