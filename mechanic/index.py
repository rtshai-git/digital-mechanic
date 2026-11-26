"""Build the search index from the six customer manuals.

    python -m mechanic.index            # all manuals, OCR for image pages
    python -m mechanic.index --no-ocr   # skip tesseract (fast check of the text layer)
    python -m mechanic.index --no-vectors

Output: DATA_DIR/index/index.sqlite with pages (full page text for get_page), chunks
(fragments with doc, PDF page and section) and chunks_fts (Russian stems, BM25).
OCR results are cached in DATA_DIR/index/ocr_cache.json: tesseract is the slow part.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

from .config import load_settings
from .documents import ENGINE_MANUALS, MANUALS, manual_path
from .pdftext import PageText, read_pages
from .textnorm import stems_text

CHUNK_CHARS = 900
OVERLAP_CHARS = 150

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE pages (doc_id TEXT, page INTEGER, source TEXT, printed TEXT, section TEXT, text TEXT,
                    PRIMARY KEY (doc_id, page));
CREATE TABLE chunks (id INTEGER PRIMARY KEY, doc_id TEXT, page INTEGER, section TEXT, kind TEXT, text TEXT);
CREATE INDEX chunks_doc ON chunks(doc_id, page);
CREATE VIRTUAL TABLE chunks_fts USING fts5(section, text, tokenize = 'unicode61 remove_diacritics 0');
"""


def _flatten(text: str) -> str:
    """One space between words, line breaks kept: what the model and the stemmer read."""
    lines = (re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines())
    return "\n".join(ln for ln in lines if ln)


def _windows(text: str) -> list[str]:
    """Fragments of about CHUNK_CHARS cut at line ends, overlapping by OVERLAP_CHARS so a
    table row or a step split by the cut is whole in one of the two."""
    lines = text.splitlines()
    out, cur = [], []
    for ln in lines:
        cur.append(ln)
        if sum(len(x) + 1 for x in cur) >= CHUNK_CHARS:
            out.append("\n".join(cur))
            tail, size = [], 0
            for x in reversed(cur):
                if size >= OVERLAP_CHARS:
                    break
                tail.insert(0, x)
                size += len(x) + 1
            cur = tail if len(tail) < len(cur) else []
    rest = "\n".join(cur)
    if rest and (not out or not out[-1].endswith(rest)):
        out.append(rest)
    return out


def _section_at(page: PageText, flat: str, pos: int, carried: str) -> str:
    """The last heading printed before position `pos` of the page, else the one carried over."""
    best, best_pos = carried, -1
    for h in page.headings:
        i = flat.find(h[:25])
        if 0 <= i <= pos and i > best_pos:
            best, best_pos = h, i
    return best


# Troubleshooting tables: "Причина | Способ (Метод) устранения", "Неисправность …"
_FAULT_TABLE = re.compile(r"(Причин[аы]( неисправност[иь])?\s+(Способ|Метод) устранения|"
                          r"Неисправность\s+.{0,40}(Способ|Метод) устранения)", re.IGNORECASE)


def _readable(text: str) -> float:
    """Share of tokens that look like words or numbers (OCR of drawings gives soup)."""
    tokens = text.split()
    if not tokens:
        return 0.0
    good = sum(1 for t in tokens if re.fullmatch(r"[А-Яа-яЁё]{3,}[.,:;]?|\d+([.,]\d+)?", t))
    return good / len(tokens)


def _drop_running_lines(pages: list[PageText]) -> None:
    """Remove running headers and footers: a line in the first or last three lines of more
    than a quarter of the pages ("Руководство по ремонту двигателей ЯМЗ-536, …")."""
    from collections import Counter

    def key(ln: str) -> str:
        return re.sub(r"\s+", " ", ln).strip()

    edge = Counter()
    for p in pages:
        lines = [ln for ln in p.text.splitlines() if ln.strip()]
        edge.update({key(ln) for ln in lines[:3] + lines[-3:]})
    running = {k for k, n in edge.items() if n > len(pages) / 4 and len(k) > 3}
    if not running:
        return
    for p in pages:
        lines = p.text.splitlines()
        nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
        edges = set(nonblank[:3] + nonblank[-3:])
        p.text = "\n".join(ln for i, ln in enumerate(lines) if not (i in edges and key(ln) in running))
        p.headings = [h for h in p.headings if key(h) not in running]


def build(data_dir: Path | None = None, *, ocr: bool = True, vectors: bool = True, log=print) -> Path:
    settings = load_settings()
    manuals_dir = settings.manuals_dir if data_dir is None else data_dir / "manuals"
    index_dir = settings.index_dir if data_dir is None else data_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    cache_path = index_dir / "ocr_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}

    tmp = index_dir / "index.sqlite.tmp"
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    report = {}
    for m in MANUALS.values():
        path = manual_path(manuals_dir, m.doc_id)
        if not path.is_file():
            raise SystemExit(f"missing manual: {path} (see README: put the customer's PDFs into data/manuals/)")
        t0 = time.time()
        pages = read_pages(path, ocr=False)
        if len(pages) != m.pages:
            log(f"  warning: {m.doc_id} has {len(pages)} pages, TZ v6 says {m.pages} — another edition?")
        if ocr:
            from .pdftext import ocr_page
            for p in pages:
                if p.source == "ocr":
                    key = f"{m.filename}#{p.page}"
                    if key not in cache:
                        cache[key] = ocr_page(path, p.page - 1, psm=11)
                        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
                    p.text = cache[key]
        _drop_running_lines(pages)
        if m.page_titles:
            for p in pages:
                first = next((ln.strip() for ln in p.text.splitlines() if ln.strip()), "")
                if 3 <= len(first) <= 120 and first[0].isupper():
                    p.headings.insert(0, re.sub(r"\s+", " ", first).rstrip("."))
        for p in pages:
            if p.source == "ocr" and _readable(p.text) < 0.6:
                p.text = ""   # a drawing: OCR yields letter soup, nothing to search or cite
        carried = ""
        n_chunks = 0
        for p in pages:
            flat = _flatten(p.text)
            kind = "ocr" if p.source == "ocr" else ("faults" if _FAULT_TABLE.search(flat) else "text")
            section_top = _section_at(p, flat, 0, carried)
            con.execute("INSERT INTO pages VALUES (?,?,?,?,?,?)",
                        (m.doc_id, p.page, p.source, p.printed, section_top,
                         flat or "[страница — чертёж или рисунок без текста]"))
            pos = 0
            for w in _windows(flat):
                start = flat.find(w[:60], pos)
                pos = max(pos, start if start >= 0 else pos)
                section = _section_at(p, flat, pos, carried)
                cur = con.execute("INSERT INTO chunks(doc_id, page, section, kind, text) VALUES (?,?,?,?,?)",
                                  (m.doc_id, p.page, section, kind, w))
                con.execute("INSERT INTO chunks_fts(rowid, section, text) VALUES (?,?,?)",
                            (cur.lastrowid, stems_text(section), stems_text(w)))
                n_chunks += 1
            if p.headings:
                carried = _section_at(p, flat, len(flat), carried)
        ocr_pages = [p.page for p in pages if p.source == "ocr"]
        report[m.doc_id] = {"pages": len(pages), "chunks": n_chunks, "ocr_pages": ocr_pages}
        log(f"  {m.doc_id}: {len(pages)} pages, {n_chunks} chunks, OCR {len(ocr_pages)} "
            f"pages, {time.time() - t0:.0f} s")
    con.execute("INSERT INTO meta VALUES ('built_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%S%z"),))
    con.execute("INSERT INTO meta VALUES ('report', ?)", (json.dumps(report, ensure_ascii=False),))
    con.execute("INSERT INTO meta VALUES ('engines', ?)", (json.dumps(ENGINE_MANUALS, ensure_ascii=False),))
    con.commit()
    con.close()
    final = index_dir / "index.sqlite"
    tmp.replace(final)
    if vectors:
        from . import vectors as vec
        t0 = time.time()
        vec.build(index_dir, log=log)
        log(f"  vectors: {time.time() - t0:.0f} s")
    return final


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ocr", action="store_true", help="do not run tesseract on image pages")
    ap.add_argument("--no-vectors", action="store_true", help="full-text index only")
    args = ap.parse_args(argv)
    print("building index…")
    path = build(ocr=not args.no_ocr, vectors=not args.no_vectors)
    print(f"done: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
