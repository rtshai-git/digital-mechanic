"""Memory by vehicle (TZ v6, B1): the current check against this vehicle's earlier checks and tickets.

Computed by code, like the verdict: the model retells these lines and does not invent history.
Checks come from the customer data (dated); tickets from our own store (С12). A ticket belongs to
the check it was made for, so "earlier" means a ticket on an earlier check, whatever its own
creation time (the demo data are dated October–November, tickets are made today).
"""
from __future__ import annotations

from .rules import Verdict, _fmt

STATUS = {"normal": "норма", "anomaly": "отклонение", "check_failed": "сбой записи"}


def _date(s: dict) -> str:
    d = (s.get("checked_at") or "")[:10]
    return f"{d[8:10]}.{d[5:7]}" if len(d) == 10 else "—"


def _check(s: dict) -> str:
    what = STATUS.get(s.get("status"), s.get("status") or "—")
    if s.get("status") == "anomaly":
        what += f" {s.get('anomaly_type')} «{s.get('anomaly_title') or s.get('anomaly_type')}», оценка {_fmt(s.get('anomaly_score'))}"
    return f"{s.get('session_id')} от {_date(s)} — {what}"


def compare(v: Verdict, history: list[dict], tickets: list[dict]) -> list[str]:
    """Short lines in the mechanic's words, most important first. `history` — this vehicle's
    checks up to and including the current one; `tickets` — this vehicle's tickets, any order."""
    prior = history[:-1]
    order = {s.get("session_id"): n for n, s in enumerate(history)}
    now = len(history) - 1
    earlier_t = sorted((t for t in tickets if order.get(t.get("session_id"), now) < now),
                       key=lambda t: order[t["session_id"]])
    this_t = [t for t in tickets if t.get("session_id") == v.session_id]
    out: list[str] = []
    if not prior:
        out.append("Это первая проверка машины в данных — сравнивать не с чем.")
    code = v.anomaly_type if v.branch == "anomaly" else None

    if code:
        same = [s for s in prior if s.get("status") == "anomaly" and s.get("anomaly_type") == code]
        if same:
            last = same[-1]
            delta = (v.anomaly_score or 0) - (last.get("anomaly_score") or 0)
            how = ("оценка выросла" if delta >= 0.05 else "оценка снизилась" if delta <= -0.05 else "оценка почти та же")
            out.append(f"Тот же тип уже был: {', '.join(_check(s) for s in same)}; {how} "
                       f"({_fmt(last.get('anomaly_score'))} → {_fmt(v.anomaly_score)}).")
        elif prior:
            out.append(f"Этот тип у машины впервые; предыдущая проверка: {_check(prior[-1])}.")
        for t in [t for t in earlier_t if t.get("anomaly_type") == code]:
            out.append(f"По этому типу уже была заявка {t['ticket_id']} (проверка {t['session_id']}, "
                       f"приоритет {t.get('urgency')}) — отклонение повторилось: проверьте, выполнены ли "
                       "работы по ней; если выполнены — причина не устранена.")
    elif v.branch == "normal":
        last_bad = [s for s in prior if s.get("status") == "anomaly"]
        if last_bad:
            out.append(f"Раньше было отклонение: {_check(last_bad[-1])}; сейчас норма.")
        for t in earlier_t:
            out.append(f"После заявки {t['ticket_id']} по {t.get('anomaly_type')} (проверка {t['session_id']}) "
                       "проверка в норме — работы, вероятно, помогли.")
    elif prior:
        out.append(f"Предыдущая проверка: {_check(prior[-1])}.")

    other = [t for t in earlier_t if t.get("anomaly_type") != code and v.branch != "normal"]
    if other:
        out.append("Другие заявки по машине: " + ", ".join(
            f"{t['ticket_id']} — {t.get('anomaly_type')} (проверка {t['session_id']})" for t in other) + ".")
    if this_t:
        out.append(f"По этой проверке уже создана заявка {this_t[0]['ticket_id']}.")
    return out


def ticket_brief(t: dict) -> dict:
    """What the model sees of an earlier ticket."""
    return {k: t.get(k) for k in ("ticket_id", "session_id", "anomaly_type", "urgency", "created_at",
                                  "conclusion", "operations")}
