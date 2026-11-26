"""Manual page as an image (FR-6), with the numbers of the answer highlighted.

A reference "manual · стр. N" is a PDF page number, so the image is rendered from the same
PDF the corpus was built from. Highlights come from the PDF text layer; a scanned page
(OCR in the corpus) has none, so its image is shown plain.
"""
from __future__ import annotations

import re
import threading
from collections import OrderedDict
from pathlib import Path

DPI = 150            # ~1240 px across an A4 page: sharp on a phone at 3x, ~150-400 KB as JPEG
CACHE_SIZE = 48
HIGHLIGHT = (1.0, 0.85, 0.0)

_lock = threading.Lock()   # one PyMuPDF document at a time; renders are short
_cache: OrderedDict = OrderedDict()
_docs: dict = {}


def page_count(pdf: Path) -> int:
    with _lock:
        return _open(pdf).page_count


def _open(pdf: Path):
    import pymupdf
    key = str(pdf)
    if key not in _docs:
        _docs[key] = pymupdf.open(pdf)
    return _docs[key]


def highlight_terms(raw: list[str]) -> list[str]:
    """Numbers worth marking: '0,25', '120-140', '7.5'. Bare short integers would mark half the page."""
    terms: list[str] = []
    for t in raw[:6]:
        t = t.strip()[:20]
        if not re.fullmatch(r"\d+(?:[.,]\d+)?(?:\s*[-–—]\s*\d+(?:[.,]\d+)?)?", t):
            continue
        for part in re.split(r"\s*[-–—]\s*", t):
            if len(part) < 3 and not re.search(r"[.,]", part):
                continue
            for v in {part, part.replace(",", "."), part.replace(".", ",")}:
                if v not in terms:
                    terms.append(v)
    return terms


def render(pdf: Path, page_no: int, terms: list[str] = ()) -> bytes:
    """JPEG of PDF page `page_no` (1-based) with `terms` highlighted where the text layer has them."""
    key = (str(pdf), page_no, tuple(terms))
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        import pymupdf
        page = _open(pdf)[page_no - 1]
        annots = []
        for t in terms:
            for quad in page.search_for(t, quads=True):
                a = page.add_highlight_annot(quad)
                a.set_colors(stroke=HIGHLIGHT)
                a.update()
                annots.append(a)
        try:
            pix = page.get_pixmap(dpi=DPI, annots=True)
            data = pix.tobytes("jpeg", jpg_quality=80)
        finally:
            for a in annots:
                page.delete_annot(a)
        _cache[key] = data
        if len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
        return data
