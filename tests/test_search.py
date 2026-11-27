"""Search over the real index: run after `python -m mechanic.index`; skipped without it."""
from pathlib import Path

import pytest

from mechanic.documents import manuals_for

INDEX = Path("data/index")
pytestmark = pytest.mark.skipif(not (INDEX / "index.sqlite").is_file(), reason="index not built")


@pytest.fixture(scope="module")
def searcher():
    from mechanic.search import Searcher
    return Searcher(INDEX)


@pytest.mark.parametrize("engine", ["ЯМЗ-236М2", "ЯМЗ-536", "ЗМЗ-5234.10", "ЗМЗ-40905.10"])
def test_only_this_engines_manuals(searcher, engine):
    own = {m.doc_id for m in manuals_for(engine)}
    for q in ("тепловой зазор клапанов", "момент затяжки шатунных болтов", "турбокомпрессор"):
        assert {f.doc_id for f in searcher.search(q, engine, top_k=10)} <= own


def test_unknown_engine_finds_nothing(searcher):
    assert searcher.search("зазор клапанов", "КАМАЗ-740") == []


def test_valve_clearance_yamz236(searcher):
    pages = {(f.doc_id, f.page) for f in searcher.search("какой зазор клапанов ставить", "ЯМЗ-236М2", top_k=5)}
    assert ("yamz236-re", 33) in pages or ("yamz236-re", 31) in pages or ("yamz236-rk", 269) in pages


def test_one_fragment_per_page(searcher):
    found = [(f.doc_id, f.page) for f in searcher.search("Какое масло заливать?", "ЗМЗ-5234.10", top_k=10)]
    assert len(found) == len(set(found)) == 10
