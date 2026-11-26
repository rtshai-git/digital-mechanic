"""Examples of docs/numcheck.md on texts as the issued PDFs give them."""
from mechanic.numcheck import check, claims, page_values, scrub

P31 = ("Зазоры регулируются в пределах 0,25 - 0,30 мм. После проворачивания коленчатого вала "
       "тепловые зазоры должны укладываться в пределы 0,20-0,40 мм. Регулировать не позже 15 мин.")
P286 = "Болты крепления крышек шатунов 200-220 (20-22)"
P320 = "- предварительный момент - Мкр=135±15 Н м;\n- довернуть болты на угол - 120±2о."
DOCS = {"re": "236-3902150-Б РЭ", "rk": "236.01.01 РК"}
PAGES = {("re", 31): P31, ("rk", 286): P286, ("rk", 320): P320}


def run(answer):
    return check(answer, DOCS, lambda d, p: PAGES.get((d, p)))


def test_range_confirmed():
    assert run("Зазор 0,25–0,30 мм (236-3902150-Б РЭ, стр. 31).").ok


def test_same_value_other_writing():
    assert run("При проверке допускается 0,2–0,4 мм (236-3902150-Б РЭ, стр. 31).").ok


def test_rounded_value_not_confirmed():
    r = run("Зазор 0,3 мм (236-3902150-Б РЭ, стр. 31).")
    assert r.ok  # 0,30 is on the page as a bound — the lenient rule accepts a bound
    r = run("Зазор 0,28 мм (236-3902150-Б РЭ, стр. 31).")
    assert not r.ok and r.unconfirmed[0].lo == 0.28


def test_second_unit_and_midpoint():
    assert run("Болты шатунов 200–220 Н·м (236.01.01 РК, стр. 286).").ok
    assert run("Это 20–22 кгс·м (236.01.01 РК, стр. 286).").ok
    assert not run("Около 210 Н·м (236.01.01 РК, стр. 286).").ok


def test_plus_minus_and_degree():
    v = page_values(P320)
    assert {135, 120, 150}.issubset(v[0])
    assert run("Предварительный момент 135±15 Н·м, затем угол 120° (236.01.01 РК, стр. 320).").ok


def test_number_from_wrong_page():
    assert not run("Зазор 0,25–0,30 мм (236.01.01 РК, стр. 286).").ok


def test_codes_pages_and_ml_values_ignored():
    text = ("Проверка S-0009, код F01, оценка 0,90 (было 0,67). Двигатель ЯМЗ-236М2. "
            "Смотрите стр. 53 и рис. 16, п. 3.")
    assert claims(text, ignore={0.9, 0.67}) == []


def test_list_under_cited_heading():
    ans = "Что проверить (236-3902150-Б РЭ, стр. 31):\n\n- зазор 0,25-0,30 мм;\n- после 15 мин не регулировать."
    assert run(ans).ok


def test_scrub_replaces_number():
    ans = "Зазор 0,28 мм (236-3902150-Б РЭ, стр. 31)."
    r = run(ans)
    out = scrub(ans, r.unconfirmed, 31)
    assert "0,28" not in out and "см. стр. 31" in out


def test_check_dates_are_not_norms():
    text = "Раньше были отклонения: 10.10 и 30.10, последняя проверка 12.11.2026."
    assert claims(text) == []
    # a number with a unit stays a claim even when it looks like a date
    assert [c.text for c in claims("Зазор 0.25 мм, момент 10.10 Н·м.")] == ["0.25", "10.10"]


def test_designations_and_table_items_are_not_norms():
    text = ("По таблице руководства 536.3902150 РЭ и 236.01.01 РК, деталь 236-3902150-Б, "
            "шатун 409051.1004045-00.\n- 11.3: зазор не отрегулирован.")
    assert claims(text) == []
    assert [c.text for c in claims("Пункт 4) зазор 0,30-0,40 мм; давление 4,6 кгс/см2.")] == ["0,30-0,40", "4,6"]


def test_table_item_at_list_line_start_is_not_a_number():
    """#14: «- 11.9 Изношены …» — a row number of the fault table, not a norm."""
    from mechanic.numcheck import claims
    got = claims("Причины:\n- 11.9 Изношены вкладыши (536.3902150 РЭ, стр. 214).\n11.10 Разрушен шатун.\n"
                 "Зазор 0,25 мм.")
    assert [c.text for c in got] == ["0,25"]


def test_range_of_two_check_scores_is_not_a_claim():
    from mechanic.numcheck import claims
    assert claims("Оценка выросла с 0,67 до 0,90 за две проверки.", {0.67, 0.9}) == []
    assert len(claims("Зазор 0,25-0,30 мм.", {0.67, 0.9})) == 1


def test_part_number_before_a_preposition_is_not_volts():
    from mechanic.numcheck import claims
    assert claims("Эти шатуны вместе с 409051 в одном двигателе ставить нельзя.") == []
    assert len(claims("Напряжение 14 В на холостых.")) == 1
