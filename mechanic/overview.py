"""Chief mechanic's view (TZ v6, B3; scenario С4): the fleet by the state of each vehicle's latest check.

Model-free: the rules (rules.py) run on every vehicle's latest check, so the summary is the same
on every run and costs nothing. Groups (organisers' meaning of priorities, 26.11):
- quarantine — high priority: defect inspection before the vehicle leaves on a trip;
- attention — medium or low priority, a failed recording (record again), or a normal check that
  the rules ask to repeat early;
- normal — the rest.
"""
from __future__ import annotations

from .fleet import Fleet
from .rules import MEANING, evaluate

GROUPS = ("quarantine", "attention", "normal")
TITLE = {"quarantine": "В карантине", "attention": "Требует внимания", "normal": "Норма"}


def _row(v, verdict, tickets) -> dict:
    s = v.latest or {}
    if verdict.branch == "anomaly":
        group = "quarantine" if verdict.priority == "high" else "attention"
        what = (verdict.anomaly_title or verdict.anomaly_type or "отклонение").lower()
        if verdict.trust == "unknown":
            what = "тип не установлен — повторить запись"
        # in quarantine every row means the same (the group says it): the meaning only elsewhere
        reason = what if group == "quarantine" else f"{what}; {MEANING[verdict.priority]}"
        if len(verdict.trend) >= 2 and verdict.trend[-1] > verdict.trend[-2]:
            reason += "; отклонение растёт"
        if verdict.stop_pages:
            reason += "; руководство велит остановить двигатель"
        if not verdict.instruction:
            reason += "; инструкции нет — дефектовка"
    elif verdict.branch == "mismatch":
        group = "attention"
        reason = (f"ошибка модели: «{(verdict.anomaly_title or verdict.anomaly_type or '').lower()}» не подходит "
                  "двигателю — повторить проверку")
    elif verdict.branch in ("check_failed", "unusable"):
        group, reason = "attention", "сбой записи — повторить запись"
    else:
        group = "attention" if verdict.recheck_early else "normal"
        reason = "норма, но проверить раньше срока" if verdict.recheck_early else "норма"
    own = [t for t in tickets if t.get("session_id") == s.get("session_id")]
    return {**v.summary(), "group": group, "priority": verdict.priority, "reason": reason,
            "anomaly_score": s.get("anomaly_score"), "stop": bool(verdict.stop_pages),
            "ticket_id": own[0]["ticket_id"] if own else None}


def _rank(r: dict) -> tuple:
    """Priority list order: quarantine first (a stop order first), then medium, a failed recording
    (nothing is known about the engine), low, an early recheck; inside — higher score first."""
    if r["group"] == "quarantine":
        k = 0 if r["stop"] else 1
    elif r["priority"] == "medium":
        k = 2
    elif r["last_status"] == "check_failed" or r["reason"].startswith("ошибка модели"):
        k = 3
    elif r["priority"] == "low":
        k = 4
    else:
        k = 5
    return (k, -(r["anomaly_score"] or 0), r["vehicle_id"])


def overview(fleet: Fleet, tickets: list[dict]) -> dict:
    rows = []
    for v in fleet.vehicles.values():
        s = v.latest
        if not s:
            continue
        verdict = evaluate(s, v.engine_model, v.history_until(s["session_id"]))
        rows.append(_row(v, verdict, [t for t in tickets if t.get("vehicle_id") == v.vehicle_id]))
    rows.sort(key=_rank)
    counts = {g: sum(1 for r in rows if r["group"] == g) for g in GROUPS}
    return {"counts": counts, "titles": TITLE, "vehicles": rows}
