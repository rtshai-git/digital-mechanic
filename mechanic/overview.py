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


# #26: the repair shop's queue is the tickets by priority — what the data has, no hours or crews.
QUEUE = {"high": "До выпуска в рейс", "medium": "На ближайшем ТО", "low": "На следующей проверке"}
_STATUS_WORD = {"normal": "норма", "anomaly": "отклонение", "check_failed": "сбой записи"}


def _ticket_row(t: dict, fleet: Fleet) -> dict:
    """A sent ticket with its status as far as the data knows it: in TOiR since the date, and what
    the next check of the vehicle (if any came after the ticket's check) showed."""
    v = fleet.get(t["vehicle_id"])
    later = []
    if v:
        idx = next((i for i, s in enumerate(v.sessions) if s["session_id"] == t.get("session_id")), None)
        later = v.sessions[idx + 1:] if idx is not None else []
    status = "передана в ТОиР"
    if later:
        s = later[-1]
        status += f"; после неё проверка {s.get('checked_at', '')[8:10]}.{s.get('checked_at', '')[5:7]}: " \
                  f"{_STATUS_WORD.get(s.get('status'), s.get('status') or '—')}"
    return {"ticket_id": t["ticket_id"], "vehicle_id": t["vehicle_id"], "session_id": t.get("session_id"),
            "created_at": t.get("created_at"), "urgency": t.get("urgency"), "anomaly_type": t.get("anomaly_type"),
            "model": v.model or v.make if v else None, "engine_model": v.engine_model if v else None,
            "garage_no": v.garage_no if v else None, "operations": len(t.get("operations") or []),
            "status": status}


def _parts(tickets: list[dict]) -> list[dict]:
    """Spare parts across tickets, the same line counted once per ticket (free text: case and spaces)."""
    from .tickets import _IF
    acc: dict[tuple, dict] = {}
    for t in tickets:
        for p in dict.fromkeys(" ".join(x.split()) for x in t.get("spare_parts") or [] if x.strip()):
            m = _IF.match(p)        # #34 №10: «если подтвердится» counted apart from the sure ones
            cond = bool(m and p[m.end():].strip())
            name = p[m.end():].strip() if cond else p
            e = acc.setdefault((cond, name.lower()), {"part": name, "conditional": cond, "count": 0, "tickets": []})
            e["count"] += 1
            e["tickets"].append(t["ticket_id"])
    return sorted(acc.values(), key=lambda e: (e["conditional"], -e["count"], e["part"].lower()))


def _stats(rows: list[dict]) -> dict:
    """Faults by type and the state by engine model, over each vehicle's latest check."""
    by_type: dict[str, dict] = {}
    for r in rows:
        if r["last_status"] == "anomaly" and r.get("last_anomaly_type") and not r["reason"].startswith(
                ("ошибка модели", "тип не установлен")):
            e = by_type.setdefault(r["last_anomaly_type"], {"code": r["last_anomaly_type"],
                                                           "title": r.get("last_anomaly_title") or r["last_anomaly_type"],
                                                           "count": 0, "urgent": 0})
            e["count"] += 1
            e["urgent"] += r["group"] == "quarantine"
    by_engine: dict[str, dict] = {}
    for r in rows:
        e = by_engine.setdefault(r["engine_model"], {"engine_model": r["engine_model"], "vehicles": 0,
                                                      **{g: 0 for g in GROUPS}})
        e["vehicles"] += 1
        e[r["group"]] += 1
    return {"by_type": sorted(by_type.values(), key=lambda e: (-e["count"], -e["urgent"], e["code"])),
            "by_engine": sorted(by_engine.values(), key=lambda e: (-e["quarantine"], -e["vehicles"], e["engine_model"]))}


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
    queue = {u: [_ticket_row(t, fleet) for t in sorted((t for t in tickets if t.get("urgency") == u),
                                                         key=lambda t: t.get("created_at") or "")]
             for u in QUEUE}
    return {"counts": counts, "titles": TITLE, "vehicles": rows, "queue": queue, "queue_titles": QUEUE,
            "stats": _stats(rows), "parts": _parts(tickets)}
