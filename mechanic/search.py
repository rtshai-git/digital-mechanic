"""Hybrid search over the manuals of ONE engine.

The engine filter is applied before ranking, in both lists: fragments of another
engine's manuals never enter the results (NFR-4; a norm from another engine is an
error by TZ v6, F4). Full text (FTS5 BM25 over Snowball stems, with the mechanics'
synonyms) and vectors (multilingual-e5) are fused by weighted reciprocal rank fusion,
the way the author's law-rag does it (prior work, docs/components.md).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .documents import MANUALS, manuals_for
from .synonyms import expand
from .textnorm import query_terms

CANDIDATES = 40
RRF_K = 60
W_FTS, W_VEC = 1.0, 1.0
BM25_WEIGHTS = (2.0, 1.0)   # section title counts double
W_FAULTS = 1.0
# A question about a symptom also searches the troubleshooting tables on their own:
# their text is two columns run together and loses to prose in plain BM25.
SYMPTOM_STEMS = set(query_terms(
    "стук стучит шум гул свист вибрация дым дымит перегрев греется течь давление "
    "троит пропуски глохнет запуск пуск не заводится мощность расход неисправность"))


@dataclass
class Fragment:
    chunk_id: int
    doc_id: str
    manual: str        # designation for references[].manual
    title: str
    page: int          # PDF page
    section: str
    kind: str
    text: str
    score: float


class Searcher:
    def __init__(self, index_dir: Path, *, use_vectors: bool = True):
        self.index_dir = index_dir
        self.con = sqlite3.connect(index_dir / "index.sqlite", check_same_thread=False)
        self.vec = None
        if use_vectors:
            from . import vectors
            loaded = vectors.load(index_dir)
            if loaded is not None:
                ids, mat = loaded
                self.vec = (ids, mat, {int(i): n for n, i in enumerate(ids)})
        self._doc_of = dict(self.con.execute("SELECT id, doc_id FROM chunks"))
        if self.vec is not None and set(int(i) for i in self.vec[0]) != set(self._doc_of):
            self.vec = None  # vectors from another build of the index: full text only

    # -- the two rankers ---------------------------------------------------------------

    def _fts(self, query: str, docs: list[str], n: int) -> list[int]:
        terms = query_terms(query)
        for phrase in expand(query):
            terms.extend(t for t in query_terms(phrase) if t not in terms)
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        marks = ",".join("?" * len(docs))
        try:
            rows = self.con.execute(
                f"SELECT f.rowid FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                f"WHERE chunks_fts MATCH ? AND c.doc_id IN ({marks}) "
                f"ORDER BY bm25(chunks_fts, ?, ?) LIMIT ?",
                (match, *docs, *BM25_WEIGHTS, n)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def _faults(self, query: str, docs: list[str], n: int) -> list[int]:
        """Troubleshooting-table fragments, only for a question about a symptom."""
        terms = set(query_terms(query))
        if not terms & SYMPTOM_STEMS:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        marks = ",".join("?" * len(docs))
        try:
            rows = self.con.execute(
                f"SELECT f.rowid FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                f"WHERE chunks_fts MATCH ? AND c.kind = 'faults' AND c.doc_id IN ({marks}) "
                f"ORDER BY bm25(chunks_fts, ?, ?) LIMIT ?",
                (match, *docs, *BM25_WEIGHTS, n)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def _vector(self, query: str, docs: list[str], n: int) -> list[int]:
        if self.vec is None:
            return []
        from .vectors import embed_query
        ids, mat, _ = self.vec
        allowed = np.array([self._doc_of.get(int(i)) in docs for i in ids])
        if not allowed.any():
            return []
        sims = mat @ embed_query(query)
        sims[~allowed] = -np.inf
        top = np.argsort(-sims)[:n]
        return [int(ids[i]) for i in top if np.isfinite(sims[i])]

    # -- public ------------------------------------------------------------------------

    def search(self, query: str, engine_model: str, top_k: int = 5) -> list[Fragment]:
        docs = [m.doc_id for m in manuals_for(engine_model)]
        if not docs or not query.strip():
            return []
        lists = [(self._fts(query, docs, CANDIDATES), W_FTS), (self._vector(query, docs, CANDIDATES), W_VEC),
                 (self._faults(query, docs, CANDIDATES), W_FAULTS)]
        scores: dict[int, float] = {}
        for ranked, w in lists:
            for rank, cid in enumerate(ranked):
                scores[cid] = scores.get(cid, 0.0) + w / (RRF_K + rank + 1)
        # One fragment per page, its best: three chunks of one page used to take three of the
        # top_k places, and the page the answer needed came sixth.
        out, pages = [], set()
        for cid, s in sorted(scores.items(), key=lambda kv: -kv[1]):
            f = self._fragment(cid, s)
            if (f.doc_id, f.page) in pages:
                continue
            pages.add((f.doc_id, f.page))
            out.append(f)
            if len(out) == top_k:
                break
        return out

    def _fragment(self, cid: int, score: float) -> Fragment:
        doc_id, page, section, kind, text = self.con.execute(
            "SELECT doc_id, page, section, kind, text FROM chunks WHERE id = ?", (cid,)).fetchone()
        m = MANUALS[doc_id]
        return Fragment(cid, doc_id, m.manual, m.title, page, section or "", kind, text, round(score, 5))

    def page(self, doc_id: str, page: int) -> dict | None:
        row = self.con.execute("SELECT source, section, text FROM pages WHERE doc_id = ? AND page = ?",
                               (doc_id, page)).fetchone()
        if row is None:
            return None
        m = MANUALS[doc_id]
        return {"doc_id": doc_id, "manual": m.manual, "title": m.title, "page": page,
                "source": row[0], "section": row[1], "text": row[2]}
