"""Page text from the customer's PDFs: the text layer where it is readable, tesseract where
the page is an image.

Prior work, disclosed in docs/components.md: `control_ratio`, `page_has_glyphs` and
`ocr_page` are copied from the author's own project docservice
(src/docservice/convert/cleanup.py and pdf.py, 2026) rather than imported, because that
repository is private and the jury must be able to build this one. Changed here: the OCR
page-segmentation mode is a parameter (drawings read better as sparse text, psm 11).
Everything else in this module is written in the sprint.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

GLYPH_CONTROL_THRESHOLD = 0.05   # docservice: normal pages ~0 %, glyph pages 27-72 %
MIN_TEXT_CHARS = 50              # less than this on a page = image page, goes to OCR
OCR_DPI = 300
OCR_TIMEOUT_S = 120


# --- from docservice -------------------------------------------------------------------

def control_ratio(text: str) -> float:
    """Share of control characters: a font without ToUnicode yields them instead of letters."""
    if not text:
        return 0.0
    control = sum(1 for c in text if ord(c) < 32 and c not in "\n\r\t")
    return control / len(text)


def page_has_glyphs(text: str) -> bool:
    return bool(text) and control_ratio(text) > GLYPH_CONTROL_THRESHOLD


def ocr_page(pdf_path: Path, page_index: int, *, psm: int = 6, langs: str = "rus+eng") -> str:
    """Render one page and run tesseract over it (CPU only)."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    try:
        pix = doc[page_index].get_pixmap(dpi=OCR_DPI)
    finally:
        doc.close()
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "page.png"
        pix.save(png)
        proc = subprocess.run(["tesseract", str(png), "stdout", "-l", langs, "--psm", str(psm)],
                              capture_output=True, text=True, timeout=OCR_TIMEOUT_S, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


# --- sprint code -----------------------------------------------------------------------

# Running page numbers and footers: a bare number, "12-3-4" section numbering of the
# YaMZ-536 repair manual, "Страница N".
_PAGE_MARK = re.compile(r"^\s*(\d{1,3}|\d{1,3}(-\d{1,3}){1,3}|Страница\s+\d{1,3})\s*$")
# A word broken at the line end: "цилин-\nдры" -> "цилиндры" (only before a lowercase letter,
# so "ЯМЗ-\n236" and list dashes survive).
_HYPHEN = re.compile(r"(\w)-\n\s*([а-яё])")


@dataclass
class PageText:
    page: int            # 1-based PDF page, the number every reference uses
    text: str
    source: str          # "text" | "ocr"
    printed: str | None  # printed page mark if found, for the offset check
    headings: list[str]  # lines set larger than body text, top to bottom


def _clean(text: str) -> tuple[str, str | None]:
    lines = [ln.rstrip() for ln in text.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    printed = None
    for idx in (0, -1):
        if lines and _PAGE_MARK.match(lines[idx]):
            printed = printed or lines[idx].strip()
            lines.pop(idx)
    text = "\n".join(lines)
    text = _HYPHEN.sub(r"\1\2", text)
    return text, printed


# Bold lines that are not section titles: warnings, notes, table continuations, figure
# captions, and the repeating sub-heads of every repair operation in the YaMZ-536 manual.
_NOT_SECTION = re.compile(r"(Рис|Рисун|Таблица|Табл|Продолжение|Внимание|Примечание|ПРЕДУПРЕЖДЕНИЕ|"
                          r"Запрещается|ВНИМАНИЕ|Ø)", re.IGNORECASE)
_SUBHEADS = {"порядок работ", "меры безопасности", "запасные части", "обозначение", "твердость",
             "способ устранения", "причина", "осмотр", "трещины", "калибр", "приспособление",
             "инструмент", "расходные материалы", "требования после завершения работ",
             "наименование", "характеристика", "характеристики"}


def _headings(page) -> list[str]:
    """Lines whose font is clearly larger than the page's body text."""
    weighted, lines = [], []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            text = " ".join(s["text"].strip() for s in spans)
            size = max(s["size"] for s in spans)
            bold = any(s.get("flags", 0) & 16 for s in spans)
            weighted.extend(s["size"] for s in spans for _ in s["text"])
            lines.append((text, size, bold))
    flat = sorted(weighted)
    if not flat:
        return []
    body = flat[len(flat) // 2]
    out = []
    for text, size, bold in lines:
        if (3 <= len(text) <= 90 and not re.fullmatch(r"[\d\W]+", text) and text[0].isupper()
                and not _NOT_SECTION.match(text) and not text.rstrip().endswith(("-", ",", "–"))
                and text.strip().rstrip(".").lower() not in _SUBHEADS
                and (size >= body * 1.15 or (bold and size >= body))):
            out.append(re.sub(r"\s+", " ", text))
    return out


def read_pages(pdf_path: Path, *, ocr: bool = True) -> list[PageText]:
    """All pages of one PDF. Image pages are OCR'd as sparse text (they are drawings)."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    pages = []
    try:
        for i, page in enumerate(doc):
            raw = page.get_text(sort=True)
            source = "text"
            if len(raw.strip()) < MIN_TEXT_CHARS or page_has_glyphs(raw):
                raw = ocr_page(pdf_path, i, psm=11) if ocr else ""
                source = "ocr"
            text, printed = _clean(raw)
            pages.append(PageText(i + 1, text, source, printed, _headings(page) if source == "text" else []))
    finally:
        doc.close()
    return pages
