from mechanic.index import _windows, _drop_running_lines
from mechanic.pdftext import PageText, _clean
from mechanic.textnorm import query_terms, stems_text


def test_windows_cover_text_and_overlap():
    text = "\n".join(f"строка {i} " + "x" * 80 for i in range(40))
    parts = _windows(text)
    assert len(parts) > 1
    assert parts[0].splitlines()[0] == text.splitlines()[0]
    assert parts[-1].splitlines()[-1] == text.splitlines()[-1]
    # overlap: the last line of a window opens the next one
    assert parts[1].splitlines()[0] in parts[0]


def test_clean_drops_page_number_and_joins_hyphenation():
    text, printed = _clean("53\nРанний впрыск топлива в цилин-\nдры\n")
    assert printed == "53"
    assert "цилиндры" in text


def test_running_header_removed():
    pages = [PageText(i, f"Руководство по ремонту двигателей ЯМЗ-536\nОперация {i}\nтекст", "text", None, [])
             for i in range(1, 9)]
    _drop_running_lines(pages)
    assert all("Руководство по ремонту" not in p.text for p in pages)
    assert pages[0].text.startswith("Операция 1")


def test_stems_match_between_question_and_text():
    assert set(query_terms("какой тепловой зазор у клапанов?")) <= set(stems_text("Тепловые зазоры клапанов").split())
    assert "0,25" in stems_text("в пределах 0,25 - 0,30 мм")
