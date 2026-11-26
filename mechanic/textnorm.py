"""Russian text to Snowball stems for SQLite FTS5.

Prior work, disclosed in docs/components.md: the approach and `WORD`, `STOP`, `norm`,
`query_terms` follow the author's own project law-rag (src/lawrag/ftsru.py, 2026),
copied because that repository is private. Changed here: stop words extended with words
mechanics use in questions; "ё" folded; numbers with a decimal comma kept as one token.
"""
from __future__ import annotations

import re
import threading

WORD = re.compile(r"\d+(?:[.,]\d+)?|[A-Za-zА-Яа-яЁё]+")
STOP = set(
    "и в во на по с со к ко о об от до за из у не ни а но или ли же для при как что это "
    "кто какой какая какие каков могу можно нужно надо если есть был была быть мне "
    "меня мой моя его ее их они он она я мы вы ты "
    "какое каким сколько где когда почему зачем ли нам нас".split()
)
_local = threading.local()


def _stemmer():
    st = getattr(_local, "st", None)
    if st is None:  # snowballstemmer objects are not thread-safe
        import snowballstemmer
        st = _local.st = snowballstemmer.stemmer("russian")
    return st


def _words(text: str | None) -> list[str]:
    return WORD.findall((text or "").lower().replace("ё", "е"))


def stems_text(text: str | None) -> str:
    """Text as space-separated stems ('тепловые зазоры' -> 'теплов зазор')."""
    return " ".join(_stemmer().stemWords(_words(text)))


def query_terms(q: str) -> list[str]:
    words = [w for w in _words(q) if w not in STOP]
    return list(dict.fromkeys(t for t in _stemmer().stemWords(words) if t))
