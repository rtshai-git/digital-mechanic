"""Defect tickets: draft, checks, mechanic's confirmation, POST to TOiR, own history (docs/ticket.md).

The model writes only the diagnosis, operations, spare parts and the pages it relies on;
the vehicle, check, fault code and priority come from the session and the rules. Every
check runs again on the mechanic's edits before sending, and only a confirmed draft is
sent, exactly as confirmed (В16).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import MANUALS, manuals_for
from .rules import Verdict
from .store import Store
from .toir import ToirError, create_ticket

EDITABLE = ("conclusion", "operations", "spare_parts", "urgency")
LEVELS = ("low", "medium", "high")
WORD = {"high": "высокий", "medium": "средний", "low": "низкий"}
# TOiR gets exactly its contract; the proposal and its grounds stay in our history (organisers 26.11, п. 6)
TOIR_KEYS = ("vehicle_id", "session_id", "anomaly_type", "conclusion", "urgency", "operations", "spare_parts",
             "references")
_CODE = re.compile(r"^F(0[1-9]|1[0-4])$")


class TicketError(Exception):
    """A check failed; the message lists every problem, for the model or the mechanic."""


class DuplicateTicket(TicketError):
    def __init__(self, existing: list[dict]):
        self.existing = existing
        super().__init__(f"по этой проверке уже создана заявка {existing[0]['ticket_id']}")


@dataclass
class Draft:
    id: str
    ticket: dict                  # the body for TOiR plus "doc" in each reference (for links)
    shown_at: int                 # number of the user message after which it was shown
    confirmed: bool = False
    ticket_id: str | None = None

    @property
    def status(self) -> str:
        return "sent" if self.ticket_id else "confirmed" if self.confirmed else "shown"


def _strings(items, name: str, errors: list[str]) -> list[str]:
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        errors.append(f"{name}: нужен список строк")
        return []
    return [x.strip() for x in items if x.strip()]


IF_CONFIRMED = "Если подтвердится: "
_IF = re.compile(r"^\s*(?:если подтвердится|при подтверждении|при необходимости|при неисправности|при износе)\s*[:—–-]?\s*",
                 re.IGNORECASE)


def _conditional(part: str) -> str:
    """#34 №10: a part needed only if the inspection confirms the fault carries one spelling of the
    prefix, so the card and the shop's parts summary can tell «точно» from «если подтвердится»."""
    m = _IF.match(part)
    return IF_CONFIRMED + part[m.end():].strip() if m and part[m.end():].strip() else part


def _parts(items: list[str]) -> list[str]:
    """m4: «При необходимости» with no part after it names nothing — dropped, not sent as a sure part."""
    return [_conditional(x) for x in items if not ((m := _IF.match(x)) and not x[m.end():].strip())]


def build(verdict: Verdict | None, vehicle_id: str, session_id: str, engine: str, seen: set,
          conclusion: str, operations, spare_parts, references) -> dict:
    """The draft body from the model's fields; raises TicketError with all problems at once."""
    if verdict is None:
        raise TicketError("сначала получи результат проверки инструментом diagnose")
    if not verdict.ticket_allowed:
        raise TicketError(f"заявка не разрешена правилами: {verdict.ticket_note}")
    errors: list[str] = []
    if not isinstance(conclusion, str) or not conclusion.strip():
        errors.append("conclusion пуст")
        conclusion = ""
    ops = _strings(operations, "operations", errors)
    if not ops and not any(e.startswith("operations") for e in errors):
        errors.append("operations пуст: нужны работы из процедур руководства")
    parts = _parts(_strings(spare_parts, "spare_parts", errors))
    own = {m.doc_id for m in manuals_for(engine)}
    refs = []
    for r in references if isinstance(references, list) else []:
        d, p = (r.get("doc"), r.get("page")) if isinstance(r, dict) else (None, None)
        if d not in own:
            errors.append(f"ссылка на {d}: это не руководство двигателя {engine}")
        elif (d, p) not in seen:
            errors.append(f"ссылка на {d} стр. {p}: эту страницу ты не открывал")
        elif not any(x["doc"] == d and x["pdf_page"] == int(p) for x in refs):
            refs.append({"manual": MANUALS[d].manual, "pdf_page": int(p), "doc": d})
    if not refs:
        errors.append("references пуст")
    if errors:
        raise TicketError("черновик не прошёл проверку: " + "; ".join(errors))
    conclusion = conclusion.strip()
    ticket = {"vehicle_id": vehicle_id, "session_id": session_id, "anomaly_type": verdict.anomaly_type,
              "conclusion": conclusion, "urgency": verdict.priority, "operations": ops,
              "spare_parts": parts, "references": refs,
              # the agent proposes (rules), the mechanic decides on the card (organisers 26.11, п. 6)
              "proposed_urgency": verdict.priority, "proposed_why": verdict.why}
    validate(ticket)
    return ticket


def apply_edits(ticket: dict, edits: dict | None) -> dict:
    """The mechanic's edits of the card (✎): only the three free fields, checked again."""
    out = dict(ticket)
    if not edits:
        return out
    unknown = set(edits) - set(EDITABLE)
    if unknown:
        raise TicketError("эти поля не редактируются: " + ", ".join(sorted(unknown)))
    errors: list[str] = []
    if "conclusion" in edits:
        c = edits["conclusion"]
        if not isinstance(c, str) or not c.strip():
            errors.append("диагноз не может быть пустым")
        else:
            out["conclusion"] = c.strip()
    if "operations" in edits:
        ops = _strings(edits["operations"], "operations", errors)
        if not ops:
            errors.append("нужна хотя бы одна работа")
        out["operations"] = ops
    if "spare_parts" in edits:
        out["spare_parts"] = _parts(_strings(edits["spare_parts"], "spare_parts", errors))
    if "urgency" in edits:
        if edits["urgency"] not in LEVELS:
            errors.append("приоритет — low, medium или high")
        else:
            out["urgency"] = edits["urgency"]
    if errors:
        raise TicketError("; ".join(errors))
    out["conclusion"] = with_choice(out)
    validate(out)
    return out


_CHOICE = re.compile(r"\s*Приоритет: предложен \w+, механик выбрал \w+\.$")


def with_choice(t: dict) -> str:
    """The conclusion with one closing line when the mechanic changed the proposed priority, so the
    ticket in TOiR shows both (its contract has one urgency field)."""
    c = _CHOICE.sub("", t["conclusion"]).rstrip()
    p = t.get("proposed_urgency")
    if p and t["urgency"] != p:
        c += f" Приоритет: предложен {WORD[p]}, механик выбрал {WORD[t['urgency']]}."
    return c


def validate(ticket: dict) -> None:
    """The TOiR contract (openapi_toir.json, TicketRequest) checked before sending."""
    errors = []
    for k in ("vehicle_id", "session_id", "conclusion"):
        if not isinstance(ticket.get(k), str) or not ticket[k].strip():
            errors.append(f"{k} пуст")
    if not _CODE.match(str(ticket.get("anomaly_type") or "")):
        errors.append(f"anomaly_type {ticket.get('anomaly_type')!r} не код F01–F14")
    if ticket.get("urgency") not in ("low", "medium", "high"):
        errors.append(f"urgency {ticket.get('urgency')!r} не low/medium/high")
    if not ticket.get("operations"):
        errors.append("operations пуст")
    if not isinstance(ticket.get("spare_parts"), list):
        errors.append("spare_parts не список")
    refs = ticket.get("references") or []
    if not refs:
        errors.append("references пуст")
    for r in refs:
        if not r.get("manual") or not isinstance(r.get("pdf_page"), int) or r["pdf_page"] < 1:
            errors.append(f"ссылка {r} не по схеме")
    if errors:
        raise TicketError("заявка не по схеме ТОиР: " + "; ".join(errors))


def toir_body(ticket: dict) -> dict:
    body = {k: ticket[k] for k in TOIR_KEYS}
    body["references"] = [{"manual": r["manual"], "pdf_page": r["pdf_page"]} for r in ticket["references"]]
    return body


async def submit(toir_url: str, store: Store, chat_id: str, draft: Draft) -> dict:
    """Send a confirmed draft; on success the ticket is in our history. Raises TicketError/ToirError."""
    if draft.ticket_id:
        raise TicketError(f"заявка уже создана: {draft.ticket_id}")
    if not draft.confirmed:
        raise TicketError("механик не подтвердил черновик; попроси подтвердить")
    validate(draft.ticket)
    res = await create_ticket(toir_url, toir_body(draft.ticket))
    tid = res.get("ticket_id")
    if not isinstance(tid, str) or not tid:
        raise ToirError("ТОиР не вернул номер заявки", 201, res)
    draft.ticket_id = tid
    rec = store.add_ticket(tid, draft.id, chat_id, draft.ticket)
    store.save_draft(draft.id, chat_id, draft.ticket, draft.status)
    return rec
