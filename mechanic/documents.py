"""Engine -> manuals map (docs/engine-documents.md, TZ v6 section 3).

`manual` is the designation the TOiR ticket expects in references[].manual.
Search is filtered by the engine's documents before ranking, so a manual of
another engine can never be cited (NFR-4).
"""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Manual:
    doc_id: str      # short stable id used in URLs and the index
    manual: str      # designation for the ticket, as in TZ v6
    title: str       # what the mechanic sees
    filename: str    # file name on the customer's disk
    pages: int       # PDF pages, to verify the issued edition
    page_titles: bool = False  # each page opens with its operation title in body font


MANUALS = {
    m.doc_id: m
    for m in (
        Manual("yamz236-re", "236-3902150-Б РЭ", "ЯМЗ-236М2 — руководство по эксплуатации",
               "ЯМЗ_236_руководство по эксплуатации.pdf", 172),
        Manual("yamz236-rk", "236.01.01 РК", "ЯМЗ-236М2 — руководство по ремонту",
               "ЯМЗ_236_руководство по РЕМОНТУ.pdf", 287),
        Manual("yamz536-re", "536.3902150 РЭ", "ЯМЗ-536 — руководство по эксплуатации",
               "yamz-536_re_2016.pdf", 285),
        Manual("yamz536-rk", "536.01.02 РК", "ЯМЗ-536 — руководство по ремонту",
               "yamz-536_rk_2013.pdf", 603, page_titles=True),
        Manual("zmz5234-rr", "Двигатели ЗМЗ-5234.10 со сцеплением. Руководство по ремонту",
               "ЗМЗ-5234.10 — руководство по ремонту", "zmz-5234_rk_2025.pdf", 158),
        Manual("zmz409-re", "Двигатели ЗМЗ-40904.10 и ЗМЗ-40905.10. Руководство по эксплуатации, "
               "техническому обслуживанию и ремонту",
               "ЗМЗ-40904.10 / 40905.10 — руководство по эксплуатации, ТО и ремонту",
               "zmz-40904-40905_rk_2025.pdf", 238),
    )
}

ENGINE_MANUALS = {
    "ЯМЗ-236М2": ("yamz236-re", "yamz236-rk"),
    "ЯМЗ-536": ("yamz536-re", "yamz536-rk"),
    "ЗМЗ-5234.10": ("zmz5234-rr",),
    "ЗМЗ-40904.10": ("zmz409-re",),
    "ЗМЗ-40905.10": ("zmz409-re",),
}


def manuals_for(engine_model: str) -> list[Manual]:
    """Manuals of one engine; unknown engine -> no manuals (never a fallback to another engine)."""
    return [MANUALS[d] for d in ENGINE_MANUALS.get(engine_model, ())]


def manual_path(manuals_dir: Path, doc_id: str) -> Path:
    return manuals_dir / MANUALS[doc_id].filename



_PAREN = re.compile(r"\(([^()]{1,320})\)")
_PART = re.compile(r"^(\s*)(.*?)[\s,:—–-]*((?:с|стр)\.\s*\d.*)$", re.S)
_SAME = re.compile(r"^(?:там же|также|то же|см\.)?$", re.I)
_MANUALISH = re.compile(r"zmz|ямз|змз|yamz|руковод|\bр[эрк]\b", re.I)


def _pages(ref: str) -> list[int]:
    """Pages of «стр. 104–105, 177» (not item numbers after «п.», «рис.», «табл.»)."""
    ref = re.split(r",?\s*(?:п|пп|рис|табл|разд)\.", ref)[0]
    out = []
    for a, b in re.findall(r"(\d{1,3})(?:\s*[–\-]\s*(\d{1,3}))?", ref):
        lo, hi = int(a), int(b or a)
        out += range(lo, hi + 1) if 0 <= hi - lo <= 20 else [lo, hi]
    return out


def designate(text: str, manuals: list[Manual], seen: set | None = None) -> str:
    """Every citation in the answer names its manual by designation, as the page and the ticket
    expect (#16). The model sometimes writes the tool's doc id («zmz5234-rr, стр. 21»), shortens a
    long ZMZ designation («ЗМЗ-5234.10, стр. 9») or leaves a bare «(стр. 214)» after a named one.

    A bare or «там же» citation takes the manual named last before it (or the only manual of
    the engine); a manual-like name maps by doc id, by kind (РЭ/РК) or to the only manual.
    Anything else is left as written.

    With `seen` — the (doc, page) the model actually read — a citation of pages it never opened in
    the named book, all of which it did open in the engine's other book, is put on that book (#33:
    the model wrote «536.01.02 РК, стр. 220» for page 220 of the РЭ it had read; the chip opened
    another book's page 220).
    """
    if not manuals:
        return text
    single = manuals[0] if len(manuals) == 1 else None
    last = single

    def which(name: str) -> Manual | None:
        n = name.lower()
        for m in manuals:
            if m.manual.lower() in n or m.doc_id in n:
                return m
        if not _MANUALISH.search(n):
            return None
        if single:
            return single
        kind = "РК" if re.search(r"\bрк\b|ремонт", n) else "РЭ" if re.search(r"\bрэ\b|эксплуат", n) else None
        hits = [m for m in manuals if kind and m.manual.endswith(kind)]
        return hits[0] if len(hits) == 1 else None

    def fix(mo: re.Match) -> str:
        nonlocal last
        out = []
        for part in mo.group(1).split(";"):
            pm = _PART.match(part)
            if not pm:
                out.append(part)
                continue
            lead, name, pages = pm.groups()
            m = which(name) or (last if _SAME.match(name.strip()) else None)
            if m is None:
                out.append(part)
                continue
            moved = False
            if seen and len(manuals) > 1:
                ps = _pages(pages)
                if ps and not any((m.doc_id, p) in seen for p in ps):
                    other = [o for o in manuals if o is not m and all((o.doc_id, p) in seen for p in ps)]
                    if len(other) == 1:
                        m, moved = other[0], True
            last = m
            out.append(part if m.manual in name and not moved else f"{lead}{m.manual}, {pages}")
        return "(" + ";".join(out) + ")"

    return _PAREN.sub(fix, text)
