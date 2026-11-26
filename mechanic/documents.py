"""Engine -> manuals map (docs/engine-documents.md, TZ v6 section 3).

`manual` is the designation the TOiR ticket expects in references[].manual.
Search is filtered by the engine's documents before ranking, so a manual of
another engine can never be cited (NFR-4).
"""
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
