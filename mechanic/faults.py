"""Fault codes F01-F14: class and the code x engine matrix (mechanic/data/fault_matrix.json).

The matrix answers, for THIS engine's manuals: is there an instruction for the code, on
which PDF pages to start, does the manual order to stop the engine. Built in the sprint
from the issued PDFs (docs/defects.md, docs/ml-rules.md step 4).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .documents import MANUALS

_PATH = Path(__file__).parent / "data" / "fault_matrix.json"


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(_PATH.read_text(encoding="utf-8"))


# TZ v6, section 5: the mock's codes F01-F14 — the mechanic sees the words, never the code (#34 №11, #41)
TITLES = {
    "F01": "клапанный механизм", "F02": "низкое давление масла", "F03": "перегрев, охлаждающая жидкость в масле",
    "F04": "ремённый привод агрегатов", "F05": "генератор", "F06": "сцепление", "F07": "коробка передач",
    "F08": "дизельная топливоподача", "F09": "турбокомпрессор, наддув", "F10": "компрессор пневмотормозов, насос ГУР",
    "F11": "рециркуляция отработавших газов", "F12": "зажигание", "F13": "подача бензина", "F14": "цепь ГРМ, гидронатяжитель",
}


def title(code: str) -> str:
    """Words for a fault code; an unknown code gives a neutral word, not the code."""
    return TITLES.get((code or "").strip().upper(), "этой неисправности")


def fault_class(code: str) -> str | None:
    for cls, codes in _data()["classes"].items():
        if code in codes:
            return cls
    return None


def cell(engine_model: str, code: str) -> dict | None:
    """{'instruction': bool, 'pages': [{doc, page}], 'note': str, 'stop': [...]} or None."""
    return _data()["matrix"].get(engine_model, {}).get(code)


def has_instruction(engine_model: str, code: str) -> bool:
    c = cell(engine_model, code)
    return bool(c and c["instruction"])


def entry_pages(engine_model: str, code: str) -> list[dict]:
    """Entry pages with the ticket designation of each manual."""
    c = cell(engine_model, code) or {}
    return [{"doc": p["doc"], "manual": MANUALS[p["doc"]].manual, "page": p["page"]} for p in c.get("pages", [])]
