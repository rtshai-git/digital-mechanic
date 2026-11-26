"""The measurement script reads citations right: doc by designation, page lists and ranges."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).parent.parent / "scripts" / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_citations_by_designation():
    text = ("Зазор 0,25-0,30 мм (236-3902150-Б РЭ, стр. 31). Затяжка шатунов (236.01.01 РК, стр. 42, 44). "
            "Чужое: (536.01.02 РК, стр. 325–326).")
    assert ev.citations(text) == [("yamz236-re", 31), ("yamz236-rk", 42), ("yamz236-rk", 44),
                                  ("yamz536-rk", 325), ("yamz536-rk", 326)]


def test_unknown_designation_kept_as_none():
    assert ev.citations("(руководство, стр. 7)") == [(None, 7)]


def test_question_set_is_well_formed():
    from mechanic.documents import MANUALS
    qs = json.loads((Path(__file__).parent.parent / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    assert 20 <= len(qs) <= 30
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert q["ref"] or q.get("refuse"), q["id"]
        for doc, page in q["ref"]:
            assert 1 <= page <= MANUALS[doc].pages, q["id"]
