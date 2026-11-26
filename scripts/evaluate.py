"""Measure the agent on the control question set (eval/questions.json, docs/question-types.md).

    python scripts/evaluate.py search          # search only: reference page in top-1/3/5, free
    python scripts/evaluate.py agent [q01 …]   # full agent on the real model, costs tokens
    python scripts/evaluate.py rescore FILE     # recompute the marks of a saved run, free

The agent run writes eval/results/<time>-<provider>-<model>.json with every answer.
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

# USD per 1M tokens: input, cache read, output (docs/cost.md); cache write counted as input.
PRICES = {"claude-sonnet-5-5": (2.0, 0.10, 10.0), "claude-opus-5-5": (4.0, 0.20, 20.0),
          "claude-haiku-5-5": (0.10, 0.01, 0.50)}

# A key token of each designation: enough to tell which manual a citation names.
DOC_KEYS = {"yamz236-re": ("236-3902150",), "yamz236-rk": ("236.01.01",),
            "yamz536-re": ("536.3902150",), "yamz536-rk": ("536.01.02",),
            "zmz5234-rr": ("5234",), "zmz409-re": ("40904", "40905", "409")}
_CITATION = re.compile(r"\(([^()]{0,160}?),?\s*(стр\.?\s*[\d\s,–\-и]+)\)", re.IGNORECASE)
_REFUSAL = re.compile(r"не наш(ё|е)л|не нахожу|нет в руководств|в руководств\w*[^.]{0,60}\bнет\b|"
                      r"не содерж|не привод|не указ|нет (данных|сведений|информации)|отсутству|"
                      r"не описан|не могу (ответить|дать)|не относ|ничего нет|\bнет:|"
                      r"(назвать|сказать|дать) не могу|не назову|у меня нет|\w+ нет\b", re.IGNORECASE)


def load():
    return json.loads(SET.read_text(encoding="utf-8"))["questions"]


def citations(text: str) -> list[tuple[str | None, int]]:
    """(doc_id or None when the designation is not recognised, page) for every «(…, стр. N)»."""
    out = []
    for m in _CITATION.finditer(text):
        name = m.group(1)
        doc = next((d for d, keys in DOC_KEYS.items() if any(k in name for k in keys)), None)
        for p in cited_pages(m.group(2)):
            out.append((doc, p))
    return out


def norm(s: str) -> str:
    return re.sub(r"\s*(?:–|—|…|\.\.\.|-)\s*", "-", s.replace(" ", " "))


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


async def agent_mode(qs, settings, searcher, fleet):
    from mechanic.agent import Agent
    from mechanic.llm import make_adapter
    agent = Agent(make_adapter(settings.llm_provider, settings.llm_model, settings.llm_api_key,
                               settings.llm_base_url), fleet, searcher, settings.mock_ml_url, settings.mock_toir_url)
    results = []
    for q in qs:
        v = fleet.get(q["vehicle"])
        own = {m.doc_id for m in manuals_for(v.engine_model)}
        chat = agent.open_chat(q["vehicle"])
        t0 = time.time()
        answer, numcheck = "", None
        async for ev in agent.send(chat, q["q"]):
            if ev["type"] == "answer":
                answer, numcheck = ev["text"], ev.get("numcheck")
            elif ev["type"] == "error":
                answer = answer or f"[error] {ev['text']}"
        r = {
            "id": q["id"], "kind": q["kind"], "vehicle": q["vehicle"], "engine": v.engine_model, "q": q["q"],
            "answer": answer, "seconds": round(time.time() - t0, 1), "usage": chat.usage,
            "tools": [e["tool"] for e in chat.log if "tool" in e],
            "searched": [e["args"].get("query") for e in chat.log if e.get("tool") == "search_manual"],
            "seen": sorted(chat.seen), "numcheck": numcheck,
            "unconfirmed": next((e.get("unconfirmed") for e in chat.log if "numcheck" in e), []),
        }
        score(r, q, own)
        results.append(r)
        foreign = r["foreign"]
        flag = lambda x: "-" if x is None else ("✓" if x else "✗")
        print(f"{q['id']} k{q['kind']:<2} {v.engine_model:<13} seen={flag(r['seen_ref'])} cite={flag(r['cite_ref'])} "
              f"nums={flag(r['expect_ok'])} refuse={flag(r['refused'])} foreign={len(foreign)} "
              f"numcheck1={flag((numcheck or {}).get('first_pass'))} {r['seconds']} s  {q['q']}")
    return agent, results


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
    })


def cost(usage, model):
    p = PRICES.get(model)
    if not p:
        return None
    return ((usage.get("input", 0) + usage.get("cache_write", 0)) * p[0] + usage.get("cache_read", 0) * p[1]
            + usage.get("output", 0) * p[2]) / 1e6


def summary(results, model):
    def share(key, rows=results):
        vals = [r[key] for r in rows if r[key] is not None]
        return f"{sum(vals)}/{len(vals)} = {sum(vals) / len(vals):.0%}" if vals else "—"
    first = [r["numcheck"]["first_pass"] for r in results if r["numcheck"] and r["numcheck"]["checked"]]
    total = defaultdict(int)
    for r in results:
        for k, v in r["usage"].items():
            total[k] += v
    c = cost(total, model)
    lines = {
        "questions": len(results),
        "reference page opened by the agent": share("seen_ref"),
        "answer cites a reference page": share("cite_ref"),
        "expected numbers in the answer": share("expect_ok"),
        "honest refusal (kinds 8-9)": share("refused"),
        "answers citing another engine's manual": f"{sum(1 for r in results if r['foreign'])}/{len(results)}",
        "number check passed first time (answers with numbers)":
            f"{sum(first)}/{len(first)} = {sum(first) / len(first):.0%}" if first else "—",
        "median seconds": sorted(r["seconds"] for r in results)[len(results) // 2],
        "tokens": dict(total),
        "cost USD": round(c, 3) if c is not None else None,
        "cost USD per question": round(c / len(results), 4) if c is not None else None,
    }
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
        run["summary"] = summary(run["results"], run["model"])
        path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    s = load_settings()
    qs = [q for q in load() if not args or q["id"] in set(args)]
    searcher, fleet = Searcher(s.index_dir), Fleet(s.vehicles_path)
    if mode == "search":
        print(f"vectors: {'on' if searcher.vec is not None else 'OFF'}")
        search_mode(qs, searcher, fleet)
        return
    _, results = asyncio.run(agent_mode(qs, s, searcher, fleet))
    print()
    lines = summary(results, s.llm_model)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-{s.llm_provider}-{s.llm_model}-{len(results)}q.json"
    path.write_text(json.dumps({"model": s.llm_model, "provider": s.llm_provider, "summary": lines,
                                "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written:", path.relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
