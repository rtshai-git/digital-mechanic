"""Measure the agent on the control question set (eval/questions.json, docs/question-types.md).

    python scripts/evaluate.py search                   # search only: reference page in top-1/3/5, free
    python scripts/evaluate.py agent [q01 …]            # agent mode (R-13) on the real model, costs tokens
    python scripts/evaluate.py pipeline [q01 …]         # pipeline mode (R-15), one call per question
    python scripts/evaluate.py pipeline --batch [q01 …] # the same through Message Batches (−50 %, slow)
    python scripts/evaluate.py rescore FILE              # recompute the marks of a saved run, free

A run writes eval/results/<time>-<mode>-<provider>-<model>.json with every answer and its
steps (chat.log: each tool signed by who called it, each model call by what it chose).
Cost is always given at the standard price (what the stand pays); a batch run adds what it
actually cost.
Metrics (docs/question-types.md): reference page in the search results; the answer cites a
reference page; expected numbers present; no page of another engine's manuals cited;
honest refusal on questions the manuals do not answer; share of answers that passed the
number check on the first pass; tokens and cost per question.
"""
import asyncio
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from mechanic.config import load_settings
from mechanic.documents import MANUALS, manuals_for
from mechanic.fleet import Fleet
from mechanic.numcheck import cited_pages
from mechanic.search import Searcher

ROOT = Path(__file__).resolve().parent.parent
SET = ROOT / "eval" / "questions.json"
OUT = ROOT / "eval" / "results"

# USD per 1M tokens: input, cache read, output (docs/cost.md); cache write (5 min) = 1.25 × input.
PRICES = {"claude-sonnet-5-5": (2.0, 0.10, 10.0), "claude-opus-5-5": (4.0, 0.20, 20.0),
          "claude-haiku-5-5": (0.10, 0.01, 0.50)}

# A key token of each designation: enough to tell which manual a citation names.
DOC_KEYS = {"yamz236-re": ("236-3902150",), "yamz236-rk": ("236.01.01",),
            "yamz536-re": ("536.3902150",), "yamz536-rk": ("536.01.02",),
            "zmz5234-rr": ("5234",), "zmz409-re": ("40904", "40905", "409")}
_PAREN = re.compile(r"\(([^()]{0,320})\)")
# a clause or item number after the page («стр. 275, п. 6.4.4») is not part of the reference
_CITATION = re.compile(r"^\s*(.{0,160}?),?\s*(стр\.?\s*[\d\s,–\-и]+?)\s*(?:,\s*(?:п|пп|разд|рис|табл)\.?\s*[\d.,\s–\-]+)?$", re.IGNORECASE)
_REFUSAL = re.compile(r"не наш(ё|е)л|не нахожу|нет в руководств|в руководств\w*[^.]{0,60}\bнет\b|"
                      r"не содерж|не привод|не указ|нет (данных|сведений|информации)|отсутству|"
                      r"не описан|не могу (ответить|дать)|не относ|ничего нет|\bнет:|"
                      r"(назвать|сказать|дать) не могу|не назову|у меня нет|\w+ нет\b|"
                      r"не отвечаю|данных не имею|не привожу|нормативы другого двигателя|"
                      r"выбери(те)?[^.]{0,20} (нужную |другую )?машину|не дам\b|взять не могу", re.IGNORECASE)   # informal tone since #25


# #32 (customer, 27.11): after «not in the manual» a concrete action, never «ask a specialist»;
# an optional «Общие знания (не из руководства)» paragraph carries no numbers.
# a question about another engine or the chassis: pick that vehicle, or the vehicle's own manual
_ACTION = re.compile(r"дефектовк|осмотр|провер\w+ (узел|состояние)|стр\.|выбери[^.]{0,20} машин|"
                     r"руководств\w*[^.]{0,30}автомобил", re.IGNORECASE)
_SPECIALIST = re.compile(r"(к|у) специалист", re.IGNORECASE)
_GENERAL = re.compile(r"Общие знания[^\n]*(?:\n(?!\s*\n)[^\n]*)*", re.IGNORECASE)


def _refusal_ok(answer: str) -> bool:
    general = " ".join(m.group(0) for m in _GENERAL.finditer(answer))
    return bool(_ACTION.search(answer)) and not _SPECIALIST.search(answer) and not re.search(r"\d", general)


_CONFLICT = re.compile(r"расхожд|расходят|противореч|по-разному|разные формулировк", re.IGNORECASE)


def load():
    return json.loads(SET.read_text(encoding="utf-8"))["questions"]


def citations(text: str) -> list[tuple[str | None, int]]:
    """(doc_id or None when the designation is not recognised, page) for every «(…, стр. N)»."""
    out = []
    # «(A, стр. 21; B, стр. 129)» holds two citations: split on «;» first (#16)
    parts = [x for p in _PAREN.finditer(text) for x in p.group(1).split(";")]
    for m in filter(None, map(_CITATION.match, parts)):
        name = m.group(1)
        doc = next((d for d, keys in DOC_KEYS.items() if any(k in name for k in keys)), None)
        for p in cited_pages(m.group(2)):
            out.append((doc, p))
    return out


_FROM_TO = re.compile(r"\bот\s+(\d[\d,.]*)\s+до\s+(\d[\d,.]*)", re.IGNORECASE)


def norm(s: str) -> str:
    """Ranges compared in one spelling: «0,25–0,30», «0,25 - 0,30» and «от 0,25 до 0,30» → «0,25-0,30»."""
    s = _FROM_TO.sub(r"\1-\2", s.replace(" ", " "))
    return re.sub(r"\s*(?:–|—|…|\.\.\.|-)\s*", "-", s)


def search_mode(qs, searcher, fleet):
    rows = []
    for q in qs:
        if not q["ref"]:
            continue
        engine = fleet.get(q["vehicle"]).engine_model
        found = [(f.doc_id, f.page) for f in searcher.search(q["q"], engine, top_k=5)]
        ref = {tuple(r) for r in q["ref"]}
        rank = next((i + 1 for i, x in enumerate(found) if x in ref), None)
        rows.append((q, rank))
        print(f"{q['id']} k{q['kind']:<2} {engine:<13} rank={rank or '-':<2} {q['q']}  top5={found}")
    n = len(rows)
    for k in (1, 3, 5):
        hit = sum(1 for _, r in rows if r and r <= k)
        print(f"top-{k}: {hit}/{n} = {hit / n:.0%}")


def make_agent(settings, searcher, fleet, mode):
    from mechanic.agent import Agent
    from mechanic.llm import make_adapter
    agent = Agent(make_adapter(settings.llm_provider, settings.llm_model, settings.llm_api_key,
                               settings.llm_base_url), fleet, searcher, settings.mock_ml_url, settings.mock_toir_url)
    agent.use_mode(mode)
    return agent


def record(q, chat, answer, numcheck, seconds):
    v = chat.vehicle
    r = {
        "id": q["id"], "kind": q["kind"], "vehicle": q["vehicle"], "engine": v.engine_model, "q": q["q"],
        "answer": answer, "seconds": seconds, "usage": chat.usage, "llm_calls": chat.llm_calls,
        "tools": [e["tool"] for e in chat.log if "tool" in e],
        "searched": [e["args"].get("query") for e in chat.log if e.get("tool") == "search_manual"],
        "seen": sorted(chat.seen), "numcheck": numcheck,
        "unconfirmed": next((e.get("unconfirmed") for e in chat.log if "numcheck" in e), []),
        "steps": [{k: e[k] for k in ("tool", "by", "llm", "chose", "usage", "seconds", "error") if k in e}
                  for e in chat.log if "tool" in e or "llm" in e],
    }
    score(r, q, {m.doc_id for m in manuals_for(v.engine_model)})
    flag = lambda x: "-" if x is None else ("✓" if x else "✗")
    print(f"{q['id']} k{q['kind']:<2} {v.engine_model:<13} seen={flag(r['seen_ref'])} cite={flag(r['cite_ref'])} "
          f"nums={flag(r['expect_ok'])} refuse={flag(r['refused'])} act={flag(r.get('refusal_ok'))} conflict={flag(r.get('conflict_ok'))} order={flag(r.get('order_ok'))} steps={flag(r.get('steps_ok'))} foreign={len(r['foreign'])} "
          f"numcheck1={flag((numcheck or {}).get('first_pass'))} calls={chat.llm_calls} {seconds} s  {q['q']}")
    return r


async def live_mode(qs, settings, searcher, fleet, mode):
    """Ordinary requests, one question after another: also the response time."""
    agent = make_agent(settings, searcher, fleet, mode)
    results = []
    for q in qs:
        chat = agent.open_chat(q["vehicle"])
        t0 = time.time()
        answer, numcheck = "", None
        async for ev in agent.send(chat, q["q"]):
            if ev["type"] == "answer":
                answer, numcheck = ev["text"], ev.get("numcheck")
            elif ev["type"] == "error":
                answer = answer or f"[error] {ev['text']}"
        results.append(record(q, chat, answer, numcheck, round(time.time() - t0, 1)))
    return results


async def batch_mode(qs, settings, searcher, fleet):
    """Pipeline through Message Batches: code prepares every request, one batch, then the same finish."""
    import anthropic
    from mechanic import pipeline
    from mechanic.llm import AnthropicAdapter
    agent = make_agent(settings, searcher, fleet, "pipeline")
    prepared = {}
    for q in qs:
        chat = agent.open_chat(q["vehicle"])
        chat.user_turns += 1
        agent.store.add_message(chat.id, "user", q["q"])
        async for _ in pipeline.ensure_verdict(agent, chat, quiet=True):
            pass
        prepared[q["id"]] = (q, chat, pipeline.prepare(agent, chat, q["q"], explain=False))
    client = anthropic.Anthropic(api_key=settings.llm_api_key or None)
    batch = client.messages.batches.create(requests=[
        {"custom_id": qid, "params": agent.llm.params(req.system, req.messages, [])}
        for qid, (_, _, req) in prepared.items()])
    print("batch", batch.id, "requests", len(prepared))
    t0 = time.time()
    while (b := client.messages.batches.retrieve(batch.id)).processing_status != "ended":
        print(f"  {int(time.time() - t0)} s: {b.request_counts}")
        time.sleep(30)
    print(f"batch ended in {int(time.time() - t0)} s: {b.request_counts}")
    results = []
    for res in client.messages.batches.results(batch.id):
        q, chat, req = prepared[res.custom_id]
        if res.result.type != "succeeded":
            results.append(record(q, chat, f"[error] batch {res.result.type}", None, None))
            continue
        step = AnthropicAdapter.parse(res.result.message)
        agent.count_llm(chat, "answer", step, time.time())
        ev = pipeline.finish(agent, chat, q["q"], step.text.strip())
        results.append(record(q, chat, ev["text"], ev["numcheck"], None))
    order = {q["id"]: n for n, q in enumerate(qs)}
    return sorted(results, key=lambda r: order[r["id"]])


def score(r, q, own):
    """Marks of one answer; recomputable from a saved run (`rescore`)."""
    answer = r["answer"]
    cites = citations(answer)
    ref = {tuple(x) for x in q["ref"]}
    # A citation whose designation was not recognised counts against this engine's docs.
    cited = {(d, p) for d, p in cites if d} | {(d, p) for d0, p in cites if d0 is None for d in own}
    foreign = sorted({(d, p) for d, p in cites if d and d not in own})
    seen = {tuple(x) for x in r["seen"]}
    r.update({
        "cited": sorted(cited, key=str), "foreign": foreign,
        "seen_ref": bool(ref & seen) if ref else None,
        "cite_ref": bool(ref & cited) if ref else None,
        "expect_ok": all(norm(x) in norm(answer) for x in q.get("expect", [])) if q.get("expect") else None,
        "refused": (bool(_REFUSAL.search(answer)) and not foreign) if q.get("refuse") else None,
        "refusal_ok": _refusal_ok(answer) if q.get("refuse") else None,
        "general_note": bool(_GENERAL.search(answer)) if q.get("refuse") else None,
        # kind 11: both sides of a contradiction cited and the contradiction named (organisers 26.11)
        "conflict_ok": (all(any(tuple(x) in cited for x in g) for g in q["conflict"])
                        and bool(_CONFLICT.search(answer))) if q.get("conflict") else None,
        "steps_ok": _steps_ok(answer) if q.get("steps") else None,
        # #22: the tightening sequence in words, or the figure named; never figure labels read as an order
        "order_ok": (all(re.search(x, answer, re.IGNORECASE) for x in q["order"])
                     and not any(x in answer for x in q.get("forbid", []))) if q.get("order") else None,
    })


_STEP = re.compile(r"^\s*(?:\d+[.)]|[-–•])\s+\S", re.MULTILINE)


def _steps_ok(answer: str) -> bool:
    """#22: a procedure as a list of at least 3 steps, with page references (per step or for the list)."""
    return len(_STEP.findall(answer)) >= 3 and "стр." in answer


def cost(usage, model):
    if usage.get("cost_usd"):                    # OpenRouter says what it charged
        return usage["cost_usd"]
    p = PRICES.get(model)
    if not p:
        return None
    return (usage.get("input", 0) * p[0] + usage.get("cache_write", 0) * p[0] * 1.25
            + usage.get("cache_read", 0) * p[1] + usage.get("output", 0) * p[2]) / 1e6


def summary(results, model, batch=False):
    def share(key, rows=results):
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        return f"{sum(vals)}/{len(vals)} = {sum(vals) / len(vals):.0%}" if vals else "—"
    first = [r["numcheck"]["first_pass"] for r in results if r["numcheck"] and r["numcheck"]["checked"]]
    total = defaultdict(int)
    for r in results:
        for k, v in r["usage"].items():
            total[k] += v
    c = cost(total, model)
    secs = sorted(r["seconds"] for r in results if r["seconds"] is not None)
    calls = [r.get("llm_calls", 0) for r in results]
    lines = {
        "questions": len(results),
        "reference page opened by the agent": share("seen_ref"),
        "answer cites a reference page": share("cite_ref"),
        "expected numbers in the answer": share("expect_ok"),
        "honest refusal (kinds 8-9)": share("refused"),
        "refusal with an action, no specialist, no numbers in general knowledge (#32)": share("refusal_ok"),
        "refusals with a general-knowledge paragraph (#32)": share("general_note"),
        "contradiction shown with both pages (kind 11)": share("conflict_ok"),
        "procedure as cited steps (#22)": share("steps_ok"),
        "procedure order or the figure named (#22)": share("order_ok"),
        "answers citing another engine's manual": f"{sum(1 for r in results if r['foreign'])}/{len(results)}",
        "number check passed first time (answers with numbers)":
            f"{sum(first)}/{len(first)} = {sum(first) / len(first):.0%}" if first else "—",
        "median seconds": secs[len(secs) // 2] if secs else None,
        "model calls per question": round(sum(calls) / len(calls), 2) if calls else None,
        "tokens": dict(total),
        "cost USD": round(c, 3) if c is not None else None,
        "cost USD per question": round(c / len(results), 4) if c is not None else None,
    }
    if batch and c is not None:
        lines["paid USD (batch, -50 %)"] = round(c / 2, 3)
    for k, v in lines.items():
        print(f"{k}: {v}")
    return lines


def main(argv):
    mode, args = (argv[0] if argv else "search"), argv[1:]
    if mode == "rescore":
        path = Path(args[0])
        run = json.loads(path.read_text(encoding="utf-8"))
        byid = {q["id"]: q for q in load()}
        for r in run["results"]:
            score(r, byid[r["id"]], {m.doc_id for m in manuals_for(r["engine"])})
        run["summary"] = summary(run["results"], run["model"], run.get("batch", False))
        path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    s = load_settings()
    ids = {a for a in args if not a.startswith("--")}
    qs = [q for q in load() if not ids or q["id"] in ids]
    searcher, fleet = Searcher(s.index_dir), Fleet(s.vehicles_path)
    if mode not in ("search", "agent", "pipeline"):
        raise SystemExit(f"unknown mode {mode}")
    if mode == "search":
        print(f"vectors: {'on' if searcher.vec is not None else 'OFF'}")
        search_mode(qs, searcher, fleet)
        return
    batch = "--batch" in argv
    if batch and mode != "pipeline":
        raise SystemExit("--batch only for pipeline")
    if batch:
        results = asyncio.run(batch_mode(qs, s, searcher, fleet))
    else:
        results = asyncio.run(live_mode(qs, s, searcher, fleet, mode))
    print()
    lines = summary(results, s.llm_model, batch)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = mode + ("-batch" if batch else "")
    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{s.llm_provider}-{s.llm_model.replace('/', '_')}-{len(results)}q.json"
    path.write_text(json.dumps({"mode": mode, "batch": batch, "model": s.llm_model, "provider": s.llm_provider,
                                "summary": lines, "results": results}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("written:", path.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
