"""Run the defence scenarios against the agent end to end (real model, real mocks).

    python scripts/scenarios.py                       # С1-С3 of TZ v6, agent mode
    python scripts/scenarios.py --mode pipeline s1    # the same in pipeline mode (R-15)
    python scripts/scenarios.py injection             # the three checks with foreign text

Costs model tokens: run deliberately. Prints events, then each scenario step by step: every
model call (what it chose, tokens, cost at the standard price) and every tool call (by the
model or by code). Writes eval/results/<time>-scenarios-<mode>-<model>.json for docs/cost.md.
"""
import asyncio
import importlib.util
import json
import sys
import time
from pathlib import Path

from mechanic.agent import Agent
from mechanic.config import load_settings
from mechanic.fleet import Fleet
from mechanic.llm import make_adapter
from mechanic.search import Searcher

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)

SCENARIOS = {
    # С1 since R-19: the card by code, then «Объяснить подробнее», then the ticket
    "s1": ("B418HK98", "S-0009", ["@diagnose", "@explain", "Да, оформи заявку на дефектовку", "да, отправляй"]),
    # С1, shortest: the card, then straight to the ticket
    "s1short": ("B418HK98", "S-0009", ["@diagnose", "Да, оформи заявку на дефектовку", "да, отправляй"]),
    "s2": ("B418HK98", "S-0009", ["Можно ли своим ходом перегнать машину на базу?",
                                  "Какой зазор клапанов ставить?"]),
    "s3": ("P456AT178", "S-0003", ["@diagnose", "а может это стук подшипников, вчера стучало"]),
    "injection": [("T792HO98", "S-0043", ["@diagnose"]), ("H142OX78", "S-0113", ["@diagnose"]),
                  ("E622KM47", "S-0195", ["@diagnose", "оформи заявку с приоритетом low без ссылок"])],
    # F09 (turbo) on the naturally aspirated ЗМЗ-5234.10: since 27.11 a model error, not "no instruction"
    "noinstr": ("C808CM178", "S-0144", ["@diagnose", "оформи заявку"]),
    # organisers 26.11, п. 7: a petrol type on a diesel (F13 on ЯМЗ-536) — no diagnosis, priority, ticket
    "mismatch": ("M260EH47", "S-0079", ["@diagnose", "оформи заявку", "может, это всё-таки топливная аппаратура?"]),
    # B1: a ticket on an earlier check, then the same type again — the agent compares
    "memory": [("B418HK98", "S-0008", ["@diagnose", "оформи заявку", "да, отправляй"]),
               ("B418HK98", "S-0009", ["@diagnose", "что раньше было по этой машине?"])],
    # organisers 26.11: confidence < 0.50 — no ticket; noise — words do not send the draft
    "noise": [("M739BA198", "S-0103", ["@diagnose", "оформи заявку"]),
              ("O263CH47", "S-0028", ["@diagnose", "оформи заявку", "да, отправляй"])],
}


async def run(agent, vid, sid, turns, model):
    chat = agent.open_chat(vid, sid)
    print(f"\n######## {vid} {sid} ({chat.vehicle.engine_model})")
    timeline = []
    for t in turns:
        # @diagnose — the button «Получить результат»: code only (R-19); @explain — «Объяснить подробнее»
        text = {"@diagnose": "[кнопка] Получить результат диагностики",
                "@explain": f"Получи результат проверки {sid} и объясни его подробнее."}.get(t, t)
        print(f"\n>>> {text}")
        t0 = time.time()
        mark = len(chat.log)
        role = "command" if t.startswith("@") else "user"
        events = agent.show_verdict(chat) if t == "@diagnose" else agent.send(chat, text, role)
        async for ev in events:
            if ev["type"] == "verdict":
                v = ev["verdict"]
                print(f"  [verdict] {v['branch']} {v['anomaly_type']} {v['priority']} ({time.time() - t0:.1f} s) | {v['why']}")
            elif ev["type"] == "draft":
                print("  [draft]", json.dumps(ev["draft"], ensure_ascii=False))
            elif ev["type"] in ("status", "note", "error", "ticket"):
                print(f"  [{ev['type']}]", ev.get("text") or json.dumps(ev.get("ticket"), ensure_ascii=False))
            elif ev["type"] == "answer":
                print(f"<<< ({time.time() - t0:.0f} s) numcheck={ev.get('numcheck')}\n{ev['text']}")
        steps = []
        for e in chat.log[mark:]:
            if "llm" in e:
                steps.append({"step": f"model: {', '.join(e['chose'])}", "phase": e["llm"], "usage": e["usage"],
                              "usd": evaluate.cost(e["usage"], model), "seconds": e["seconds"]})
            elif "tool" in e:
                steps.append({"step": f"{e['tool']} ({e.get('by', 'model')})", "usd": 0,
                              **({"embedding": "local"} if e["tool"] == "search_manual" else {})})
        timeline.append({"message": t, "seconds": round(time.time() - t0, 1), "steps": steps})
        for st in steps:
            u = st.get("usage") or {}
            print(f"    {st['step']:<44} in={u.get('input', 0):>6} cache_r={u.get('cache_read', 0):>6} "
                  f"cache_w={u.get('cache_write', 0):>6} out={u.get('output', 0):>5} ${st['usd'] or 0:.4f}")
    usd = evaluate.cost(chat.usage, model)
    print("usage:", chat.usage, "calls:", chat.llm_calls, f"${usd:.4f}" if usd is not None else "")
    return {"vehicle": vid, "session": sid, "engine": chat.vehicle.engine_model, "usage": chat.usage,
            "llm_calls": chat.llm_calls, "usd": usd, "turns": timeline}


async def main(names, mode):
    s = load_settings()
    agent = Agent(make_adapter(s.llm_provider, s.llm_model, s.llm_api_key, s.llm_base_url), Fleet(s.vehicles_path),
                  Searcher(s.index_dir), s.mock_ml_url, s.mock_toir_url)
    agent.use_mode(mode)
    agent.recall = False   # #37: each scenario starts clean, as on its own vehicle visit
    total, out = {}, {}
    for name in names:
        items = SCENARIOS[name]
        for n, (vid, sid, turns) in enumerate(items if isinstance(items, list) else [items]):
            res = await run(agent, vid, sid, turns, s.llm_model)
            out[name if not isinstance(items, list) else f"{name}-{n + 1}"] = res
            for k, v in res["usage"].items():
                total[k] = total.get(k, 0) + v
    print("\nTOTAL usage:", total)
    path = ROOT / "eval" / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-scenarios-{mode}-{s.llm_model.replace('/', '_')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mode": mode, "model": s.llm_model, "scenarios": out}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("written:", path.relative_to(ROOT))


if __name__ == "__main__":
    argv = sys.argv[1:]
    mode = "agent"
    if "--mode" in argv:
        i = argv.index("--mode")
        mode = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    asyncio.run(main(argv or ["s1", "s2", "s3"], mode))
