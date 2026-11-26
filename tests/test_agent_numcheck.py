"""The agent's answer path with a scripted model: wrong number -> one rewrite -> pointer."""
import asyncio
from pathlib import Path

import pytest

from mechanic.config import _find_vehicles
from mechanic.llm import Adapter, Step

pytestmark = pytest.mark.skipif(not (Path("data/index/index.sqlite").is_file()
                                     and _find_vehicles(Path("data")).is_file()), reason="data not present")


class Scripted(Adapter):
    provider = "test"

    def __init__(self, answers):
        self.answers = list(answers)
        self.seen_user = []

    def user(self, text):
        self.seen_user.append(text)
        return {"role": "user", "content": text}

    def tool_results(self, results):
        return []

    async def step(self, system, history, tools):
        text = self.answers.pop(0)
        return Step(text, [], {"role": "assistant", "content": text}, "end", {})


def make(answers):
    from mechanic.agent import Agent
    from mechanic.fleet import Fleet
    from mechanic.search import Searcher
    llm = Scripted(answers)
    agent = Agent(llm, Fleet(_find_vehicles(Path("data"))), Searcher(Path("data/index"), use_vectors=False),
                  "http://127.0.0.1:9", "http://127.0.0.1:9")
    return agent, llm


def answer_of(agent, text):
    chat = agent.open_chat("B418HK98", "S-0009")
    events = asyncio.run(_collect(agent.send(chat, text)))
    return [e for e in events if e["type"] == "answer"][0], chat


async def _collect(gen):
    return [e async for e in gen]


def test_rewrite_fixes_number():
    agent, llm = make(["Зазор 0,28 мм (236-3902150-Б РЭ, стр. 33).",
                       "Зазор 0,25 - 0,30 мм (236-3902150-Б РЭ, стр. 33)."])
    ans, chat = answer_of(agent, "какой зазор?")
    assert "0,25 - 0,30" in ans["text"] and ans["numcheck"]["first_pass"] is False
    assert any("Проверка чисел" in u for u in llm.seen_user)
    assert chat.log[-1]["after_rewrite"] == []


def test_still_wrong_becomes_pointer():
    agent, _ = make(["Зазор 0,28 мм (236-3902150-Б РЭ, стр. 33).", "Зазор 0,28 мм (236-3902150-Б РЭ, стр. 33)."])
    ans, _ = answer_of(agent, "какой зазор?")
    assert "0,28" not in ans["text"] and "см. стр. 33" in ans["text"]


def test_rules_threshold_is_not_a_manual_number():
    from mechanic.numcheck import check
    from mechanic.rules import PROBABLE
    text = "Заявку оформить нельзя: уверенность 0,48 ниже порога 0,50."
    assert not check(text, {"d": "X"}, lambda d, p: "", {0.48}).ok
    assert check(text, {"d": "X"}, lambda d, p: "", {0.48, PROBABLE}).ok
