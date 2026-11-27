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


def test_two_citations_in_one_bracket():
    # #16: «(A, стр. 21; B, стр. 129)» — both pages count, not only the last one
    assert ev.citations("Момент (zmz5234-rr, стр. 21; zmz5234-rr, стр. 129).") == [
        ("zmz5234-rr", 21), ("zmz5234-rr", 129)]


def test_designate_doc_ids_and_short_names_on_a_one_manual_engine():
    from mechanic.documents import designate, manuals_for
    zmz = manuals_for("ЗМЗ-5234.10")
    d = zmz[0].manual
    text = "А (zmz5234-rr, стр. 21; zmz5234-rr, с. 129). Б (ЗМЗ-5234.10, стр. 9). В (стр. 28). Г (там же, стр. 3). файл zmz5234-rr"
    assert designate(text, zmz) == (f"А ({d}, стр. 21; {d}, с. 129). Б ({d}, стр. 9). В ({d}, стр. 28). "
                                    f"Г ({d}, стр. 3). файл zmz5234-rr")


def test_designate_bare_page_takes_the_manual_named_before_it():
    from mechanic.documents import designate, manuals_for
    yamz = manuals_for("ЯМЗ-536")
    re_, rk = (m.manual for m in yamz)
    text = f"Зазор (стр. 5). Масло ({re_}, стр. 214). Форсунки (стр. 216). Затяжка (ЯМЗ-536 РК, стр. 40). Ещё (стр. 41). (yamz536-re, стр. 9)"
    assert designate(text, yamz) == (f"Зазор (стр. 5). Масло ({re_}, стр. 214). Форсунки ({re_}, стр. 216). "
                                     f"Затяжка ({rk}, стр. 40). Ещё ({rk}, стр. 41). ({re_}, стр. 9)")


def test_designate_leaves_other_brackets_and_foreign_manuals():
    from mechanic.documents import designate, manuals_for
    text = "(таблица моментов — стр. 21) (yamz236-re, стр. 3) (0,25 мм) (см. рис. 5)"
    assert designate(text, manuals_for("ЯМЗ-536")) == text


def test_unknown_designation_kept_as_none():
    assert ev.citations("(руководство, стр. 7)") == [(None, 7)]


def test_question_set_is_well_formed():
    from mechanic.documents import MANUALS
    qs = json.loads((Path(__file__).parent.parent / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    assert 20 <= len(qs) <= 60
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        assert q["ref"] or q.get("refuse"), q["id"]
        for doc, page in q["ref"]:
            assert 1 <= page <= MANUALS[doc].pages, q["id"]


def test_norm_reads_from_to_as_a_range():
    norm = ev.norm
    assert norm("7-12") in norm("прогиб от 7 до 12 мм")
    assert norm("0,25-0,30") in norm("зазор 0,25 – 0,30 мм")
    assert norm("50") in norm("от 50 до 62 Н·м")


def test_steps_need_a_list_with_pages():
    listed = "1. Снять крышку (РЭ, стр. 20).\n2. Повернуть вал (РЭ, стр. 21).\n3. Проверить щупом."
    assert ev._steps_ok(listed)
    assert not ev._steps_ok("Порядок — см. рис. 6 (РЭ, стр. 23).")
    assert not ev._steps_ok("- шаг\n- шаг\n- шаг")


def test_citation_moves_to_the_book_actually_read():
    """#33: «РК, стр. 220» for a page read only in the РЭ goes to the РЭ; a page read in the РК stays."""
    from mechanic.documents import designate, manuals_for
    ms = manuals_for("ЯМЗ-536")
    seen = {("yamz536-re", 220), ("yamz536-re", 104), ("yamz536-re", 105), ("yamz536-rk", 564)}
    text = ("Муфта (536.01.02 РК, стр. 220). Метки (536.01.02 РК, стр. 104–105). "
            "Ремень (536.01.02 РК, стр. 564). Пункт (536.01.02 РК, стр. 220, п. 16.4). Не читал (536.01.02 РК, стр. 300).")
    out = designate(text, ms, seen)
    assert "(536.3902150 РЭ, стр. 220)" in out and "(536.3902150 РЭ, стр. 104–105)" in out
    assert "(536.01.02 РК, стр. 564)" in out and "(536.3902150 РЭ, стр. 220, п. 16.4)" in out
    assert "(536.01.02 РК, стр. 300)" in out
    assert designate(text, ms) == designate(text, ms, None)
