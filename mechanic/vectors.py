"""Sentence vectors of the index fragments (multilingual-e5 on CPU).

The vectors are a float16 matrix in a file, searched by brute force: ~3 thousand
fragments take milliseconds, a vector database is not needed. Manual texts never leave
the machine.
"""
from __future__ import annotations

import os
import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "intfloat/multilingual-e5-base"
# Two threads: the host runs on a temporary 180 W PSU (host runbook), no CPU bursts.
THREADS = int(os.environ.get("EMBED_THREADS", "2"))


def model_name() -> str:
    return os.environ.get("EMBED_MODEL", DEFAULT_MODEL)


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(THREADS)
    return SentenceTransformer(model_name(), device="cpu")


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    vecs = _model().encode([f"passage: {t}" for t in texts], batch_size=batch_size,
                           normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return np.asarray(_model().encode([f"query: {text}"], normalize_embeddings=True)[0], dtype=np.float32)


def build(index_dir: Path, log=print) -> None:
    con = sqlite3.connect(index_dir / "index.sqlite")
    rows = con.execute("SELECT id, section, text FROM chunks ORDER BY id").fetchall()
    con.close()
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    texts = [(f"{r[1]}\n{r[2]}" if r[1] else r[2]) for r in rows]
    log(f"  vectors: {len(texts)} fragments, {model_name()}, {THREADS} threads…")
    vecs = embed_passages(texts)
    np.save(index_dir / "vectors.npy", vecs.astype(np.float16))
    np.save(index_dir / "vector_ids.npy", ids)
    (index_dir / "vectors.model").write_text(model_name(), encoding="utf-8")


def load(index_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    vp, ip, mp = index_dir / "vectors.npy", index_dir / "vector_ids.npy", index_dir / "vectors.model"
    if not (vp.is_file() and ip.is_file()):
        return None
    if mp.is_file() and mp.read_text(encoding="utf-8").strip() != model_name():
        return None  # built with another model: query vectors would not match
    return np.load(ip), np.load(vp).astype(np.float32)
