"""Check the numbers of an answer against the manual pages it cites (docs/numcheck.md).

Every number a mechanic could apply to the engine — clearance, torque, pressure,
temperature, time — must stand on a page that the same paragraph cites. The check runs
after the model's answer and before the mechanic sees it. Deterministic, no model.

Pragmatic scope (sprint): a number is checked when it carries a decimal part, forms a
range, or is followed by a unit; bare small integers ("в одном цилиндре", "п. 3") are not.
Units are never converted: "20 кгс·м" for "200 Н·м" on the page is not confirmed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NUM = r"\d+(?:[.,]\d+)?"
DASH = r"\s*(?:-|–|—|…|\.\.\.|до)\s*"
UNITS = (r"мм|мкм|см|м\b|Н\s?·?\s?м|Нм|кгс\s?·?\s?м|кгс/см2|кгс/см²|кгс|МПа|кПа|бар|атм|°\s?C|°\s?С|°|"
         r"град\w*|мин(?:-1|⁻¹|ут\w*)?|об/мин|с\b|сек\w*|ч\b|час\w*|км|л\b|литр\w*|%|В\b|А\b|кВт|л\.с\.")
_RANGE = re.compile(rf"(?<![\w.,\-/])({NUM}){DASH}({NUM})(?![\d])")
_SINGLE = re.compile(rf"(?<![\w.,\-/])({NUM})(?![\d.,]*\d)")
_PM = re.compile(rf"({NUM})\s*±\s*({NUM})")
_UNIT_AFTER = re.compile(rf"^\s*\)?\s*(?:{UNITS})", re.IGNORECASE)
# Things that look like numbers but are not norms: page refs, codes, designations, items.
_SKIP_BEFORE = re.compile(r"(стр\.?|с\.|страниц\w*|рис\.?|рисун\w*|п\.|пункт\w*|разд\w*|табл\w*|"
                          r"таблиц\w*|№|F|S-|TKT-|D-|ЯМЗ-|ЗМЗ-|УАЗ|ПАЗ|МАЗ)\s*$", re.IGNORECASE)
_CITE = re.compile(r"стр\.?\s*((?:\d{1,3}\s*(?:[–\-]\s*\d{1,3})?\s*(?:,|и)\s*)*\d{1,3}(?:\s*[–\-]\s*\d{1,3})?)",
                   re.IGNORECASE)


# Not norms: dates of checks ("10.10", "30.10.2026"; Russian decimals use a comma), manual and
# part designations ("536.3902150", "236.01.01", "409051.1004045-00"), table items ("11.3:").
_DATE = re.compile(r"(?<![\w.,])(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])(?:\.(?:\d{4}|\d{2}))?(?![\w.,]*\d)")
_CODE = re.compile(r"(?<![\w.,])\d+(?:[.\-]\d+)*[.\-]\d{4,}[\w.\-]*|(?<![\w.,])\d+\.\d+\.\d+[\w.\-]*")
# Table items: "11.3: …", "11.3) …", and a list line starting with one: "- 11.9 Изношены …" (#14).
_ITEM = re.compile(r"(?<![\w.,])\d+(?:\.\d+)+(?=\s*[:)]\s)|"
                   r"^[ \t]*(?:[-–•*][ \t]*)?\d+(?:\.\d+)+(?=[ \t]+[А-ЯЁA-Z])", re.MULTILINE)


def _f(s: str) -> float:
    return float(s.replace(",", "."))


@dataclass
class Claim:
    text: str                 # as written in the answer
    lo: float
    hi: float                 # == lo for a single value
    para: int


@dataclass
class Result:
    ok: bool
    checked: int
    unconfirmed: list[Claim] = field(default_factory=list)
    cited: list[tuple[str, int]] = field(default_factory=list)


# --- numbers of a page ------------------------------------------------------------------------

def page_values(text: str) -> tuple[set[float], set[tuple[float, float]]]:
    """All single values and ranges on a page, normalised (comma -> dot, ± -> range)."""
    t = re.sub(r"(\d)о\b", r"\1°", text)            # "120±2о" -> degree
    singles, ranges = set(), set()
    for m in _PM.finditer(t):
        n, d = _f(m.group(1)), _f(m.group(2))
        singles.update({n, round(n - d, 6), round(n + d, 6)})
        ranges.add((round(n - d, 6), round(n + d, 6)))
    for m in _RANGE.finditer(t):
        a, b = _f(m.group(1)), _f(m.group(2))
        if a <= b:
            ranges.add((a, b))
    for m in re.finditer(NUM, t):
        singles.add(_f(m.group(0)))
    return singles, ranges


# --- numbers of an answer ---------------------------------------------------------------------

def _paragraphs(answer: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", answer) if p.strip()]


def _strip_citations(p: str) -> str:
    """Remove "(designation, стр. N)" and "стр. N" so page numbers are not taken as claims."""
    p = re.sub(r"\([^()]*стр\.?[^()]*\)", " ", p, flags=re.IGNORECASE)
    return _CITE.sub(" ", p)


def claims(answer: str, ignore: set[float] | None = None) -> list[Claim]:
    ignore = ignore or set()
    out = []
    for i, para in enumerate(_paragraphs(answer)):
        body = _strip_citations(para)
        body = _DATE.sub(lambda m: m.group(0) if _UNIT_AFTER.match(body[m.end():]) else " " * len(m.group(0)), body)
        body = _ITEM.sub(lambda m: " " * len(m.group(0)), _CODE.sub(lambda m: " " * len(m.group(0)), body))
        taken = []
        for m in _RANGE.finditer(body):
            if _SKIP_BEFORE.search(body[:m.start()]):
                continue
            a, b = _f(m.group(1)), _f(m.group(2))
            if a > b:
                continue
            if a in ignore and b in ignore:   # "с 0,67 до 0,90": two scores of the checks, not a norm
                taken.append((m.start(), m.end()))
                continue
            out.append(Claim(m.group(0).strip(), a, b, i))
            taken.append((m.start(), m.end()))
        for m in _SINGLE.finditer(body):
            if any(s <= m.start() < e for s, e in taken):
                continue
            if _SKIP_BEFORE.search(body[:m.start()]):
                continue
            raw = m.group(1)
            v = _f(raw)
            decimal = "," in raw or "." in raw
            unit = bool(_UNIT_AFTER.match(body[m.end():]))
            if not (decimal or unit) or v in ignore:
                continue
            if not decimal and len(raw.strip()) >= 5:
                continue  # a part number or designation ("шатун 409051 в двигателе" is not 409051 V)
            if re.match(r"^\s*\.", body[m.end():]) and not unit and body[:m.start()].rstrip().endswith("\n"):
                continue  # "1." list numbering
            out.append(Claim(raw, v, v, i))
    return out


def cited_pages(paragraph: str) -> list[int]:
    pages = []
    for m in _CITE.finditer(paragraph):
        for part in re.split(r"\s*(?:,|и)\s*", m.group(1)):
            r = re.match(r"(\d{1,3})\s*[–\-]\s*(\d{1,3})", part.strip())
            if r:
                a, b = int(r.group(1)), int(r.group(2))
                pages.extend(range(a, b + 1) if 0 <= b - a <= 5 else [a, b])
            elif part.strip().isdigit():
                pages.append(int(part.strip()))
    return pages


# --- the check --------------------------------------------------------------------------------

def check(answer: str, engine_docs: dict[str, str], page_text, ignore: set[float] | None = None) -> Result:
    """`engine_docs` — doc_id -> designation for THIS engine; `page_text(doc, page)` -> text or None.

    A number is confirmed by a page cited in its own paragraph; a paragraph without citations
    may lean on the pages cited anywhere in the answer (a list under a cited heading).
    """
    paras = _paragraphs(answer)
    per_para = []
    for p in paras:
        nums = cited_pages(p)
        named = [d for d, des in engine_docs.items() if des.split(".")[0][:12].lower() in p.lower()]
        docs = named or list(engine_docs)
        per_para.append([(d, n) for n in nums for d in docs])
    all_cited = sorted({x for pp in per_para for x in pp})
    cache: dict[tuple[str, int], tuple[set, set] | None] = {}

    def values(doc, page):
        if (doc, page) not in cache:
            t = page_text(doc, page)
            cache[(doc, page)] = page_values(t) if t else None
        return cache[(doc, page)]

    found = claims(answer, ignore)
    bad = []
    for c in found:
        pages = per_para[c.para] or all_cited
        ok = False
        for doc, page in pages:
            v = values(doc, page)
            if not v:
                continue
            singles, ranges = v
            if c.lo == c.hi:
                ok = c.lo in singles
            else:
                ok = (c.lo, c.hi) in ranges or (c.lo in singles and c.hi in singles)
            if ok:
                break
        if not ok:
            bad.append(c)
    return Result(not bad, len(found), bad, all_cited)


def scrub(answer: str, bad: list[Claim], fallback_page: int | None) -> str:
    """Replace unconfirmed numbers by a pointer to the page instead of an unchecked figure."""
    paras = _paragraphs(answer)
    for c in bad:
        p = paras[c.para]
        pages = cited_pages(p)
        ref = pages[0] if pages else fallback_page
        repl = f"значение — см. стр. {ref}" if ref else "значение — см. руководство"
        paras[c.para] = re.sub(rf"{re.escape(c.text)}(\s*(?:{UNITS}))?", repl, p, count=1, flags=re.IGNORECASE)
    return "\n\n".join(paras)
