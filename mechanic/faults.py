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
