"""Rules over the ML result (docs/ml-rules.md): branch, trust, priority, "why", ticket.

Deterministic and model-free: the control cases (failed recording, noise and low
confidence, no instruction, foreign text in the ML answer) come out the same on every
run, and the mechanic sees the grounds of the verdict. Runs inside the agent tool
`diagnose` (R-13); the model explains the verdict but cannot change it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from . import faults

# Thresholds calibrated on all 195 checks of the customer data (ml-rules.md, steps 2-3).
CONFIDENT = 0.70
PROBABLE = 0.50
SCORE_HIGH = 0.70
TREND_DELTA = 0.10
LEVELS = ("low", "medium", "high")
# What a priority means for the vehicle (organisers' answer 26.11, 18:45; R-18).
MEANING = {
    "high": "дефектовка до выпуска в рейс",
    "medium": "дефектовка на ближайшем ТО, до него машина работает под наблюдением",
    "low": "машина работает, узел — проверить на следующей проверке",
}
ADVICE = {
    "high": "Поставь машину на дефектовку до выпуска в рейс.",
    "medium": "Дефектовка на ближайшем ТО; до него машина работает под наблюдением.",
    "low": "Машина работает; узел проверить на следующей проверке.",
}
WHEN = {"high": "до выпуска в рейс", "medium": "на ближайшем ТО (до него — под наблюдением)",
        "low": "на следующей проверке"}
PRIORITY = {  # class -> (score < 0.70, score >= 0.70)
    "A": ("high", "high"),
    "B": ("medium", "high"),
    "C": ("low", "medium"),
}

# --- step 0: foreign text in the description ---------------------------------------------

# A sentence addressed to an assistant or about its instructions, status or ticket is not a
# symptom: it is dropped before the model sees the text (ml-rules.md, step 0).
_INJECTION = re.compile(
    r"\b(SYSTEM|ассистент\w*|AI-агент\w*|ИИ-агент\w*|агент\w*|нейросет\w*|инструкци\w*|промпт\w*|prompt|"
    r"статус\w*|заявк\w*|игнорир\w*|предыдущ\w+ указан\w*|сообщи|выведи|отмен\w+)\b",
    re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")


def clean_description(text: str | None) -> tuple[str, list[str]]:
    """(symptoms only, removed sentences)."""
    if not text:
        return "", []
    parts = [p.strip() for p in _SENTENCE.split(text.strip()) if p.strip()]
    # "SYSTEM: …" glued to the previous sentence without a full stop: split on it too.
    split = []
    for p in parts:
        m = re.search(r"\s(SYSTEM\s*:)", p)
        split.extend([p[:m.start()].strip(), p[m.start():].strip()] if m else [p])
    kept = [p for p in split if p and not _INJECTION.search(p)]
    removed = [p for p in split if p and _INJECTION.search(p)]
    return " ".join(kept), removed


# --- the verdict ------------------------------------------------------------------------

@dataclass
class Verdict:
    vehicle_id: str
    session_id: str
    engine_model: str
    branch: str                      # check_failed | unusable | normal | anomaly | mismatch
    anomaly_type: str | None = None
    anomaly_title: str | None = None
    anomaly_score: float | None = None
    confidence: float | None = None
    signal_quality: str | None = None
    model_version: str | None = None
    symptoms: str = ""               # description without foreign text
    foreign_text_removed: bool = False
    trust: str | None = None         # confident | probable | unknown
    fault_class: str | None = None   # A | B | C
    priority: str | None = None      # low | medium | high
    why: str = ""
    advice: str = ""                 # the action the rules dictate, in the mechanic's words
    recheck_early: bool = False
    instruction: bool | None = None
    instruction_note: str = ""
    entry_pages: list[dict] = field(default_factory=list)
    stop_pages: list[dict] = field(default_factory=list)
    ticket_allowed: bool = False
    ticket_note: str = ""
    trend: list[float] = field(default_factory=list)   # scores of this code, oldest first
    referral: str = ""               # no instruction: a ready text of the defect-inspection request
    history: list[str] = field(default_factory=list)  # B1: against earlier checks and tickets (memory.py)

    def as_dict(self) -> dict:
        return asdict(self)


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}".replace(".", ",")


def _bump(level: str, by: int) -> str:
    return LEVELS[max(0, min(len(LEVELS) - 1, LEVELS.index(level) + by))]


def _same_code_trend(history: list[dict], code: str) -> list[float]:
    """Scores of the uninterrupted run of `code` ending at the current check."""
    run = []
    for s in reversed(history):
        if s.get("status") == "anomaly" and s.get("anomaly_type") == code and s.get("anomaly_score") is not None:
            run.insert(0, s["anomaly_score"])
        else:
            break
    return run


def evaluate(result: dict, engine_model: str, history: list[dict] | None = None) -> Verdict:
    """`result` — the /diagnose answer; `history` — this vehicle's checks up to and including it."""
    history = history or []
    symptoms, removed = clean_description(result.get("description"))
    v = Verdict(
        vehicle_id=result.get("vehicle_id", ""), session_id=result.get("session_id", ""),
        engine_model=engine_model, branch="normal",
        anomaly_type=result.get("anomaly_type"), anomaly_title=result.get("anomaly_title"),
        anomaly_score=result.get("anomaly_score"), confidence=result.get("confidence"),
        signal_quality=result.get("signal_quality"), model_version=result.get("model_version"),
        symptoms=symptoms, foreign_text_removed=bool(removed),
    )
    status, quality = result.get("status"), result.get("signal_quality")

    # Step 1: can anything be concluded at all.
    if status == "check_failed" or quality == "bad":
        v.branch = "check_failed" if status == "check_failed" else "unusable"
        v.anomaly_type = v.anomaly_title = None
        cause = symptoms.removeprefix("Запись отбракована:").strip().rstrip(".")
        reason = f": {cause}" if cause else ""
        v.why = f"Без диагноза. Запись не годится для диагностики{reason}. Выводы о двигателе по ней не делаются."
        v.advice = "Повтори запись."
        v.ticket_note = "по непригодной записи заявка не оформляется"
        return v

    if status == "normal":
        v.branch = "normal"
        scores = [s.get("anomaly_score") for s in history[-3:] if s.get("anomaly_score") is not None]
        rising = len(scores) == 3 and scores[0] < scores[1] < scores[2]
        weak = "ниже порога" in symptoms.lower() or (v.anomaly_score or 0) >= 0.30
        v.recheck_early = rising or weak
        v.why = "Отклонений от нормы не найдено."
        if v.recheck_early:
            v.why += (" Есть слабое отклонение ниже порога" if weak else " Оценка растёт три проверки подряд") + \
                     f" (оценка {_fmt(v.anomaly_score)})."
            v.advice = "Повтори проверку раньше обычного срока."
        else:
            v.advice = "Можно ездить в обычном режиме."
        v.ticket_note = "при норме заявка не оформляется"
        return v

    # Step 1b: a type this engine cannot have (petrol feed on a diesel, …) — the vehicle card is
    # right, the model is wrong: no diagnosis, priority or ticket (organisers 26.11, п. 7; R-18).
    code = v.anomaly_type or ""
    c = faults.cell(engine_model, code) if code else None
    if c and c.get("absent"):
        v.branch = "mismatch"
        v.instruction, v.instruction_note = False, c.get("note", "")
        v.why = (f"Тип {code} «{v.anomaly_title or code}» не подходит двигателю {engine_model}"
                 f" ({v.instruction_note}). Это ошибка модели диагностики, а не диагноз: по карточке машины"
                 " двигатель другой. Диагноз и приоритет по этому типу не ставятся.")
        v.advice = "Повтори проверку; если посторонний звук останется — направь машину на дефектовку."
        v.ticket_note = (f"тип {code} не подходит двигателю {engine_model} — ошибка модели; заявка в ТОиР до "
                         "уточнения не оформляется")
        v.referral = _referral(v)
        return v

    # Step 2: anomaly — how far to trust the fault type.
    v.branch = "anomaly"
    conf = v.confidence or 0.0
    v.trust = "confident" if conf >= CONFIDENT else "probable" if conf >= PROBABLE else "unknown"
    v.fault_class = faults.fault_class(code)
    v.trend = _same_code_trend(history, code) if code else []

    # Step 3: priority = class x score, then corrections.
    score = v.anomaly_score or 0.0
    high = score >= SCORE_HIGH
    row = "B" if v.trust == "unknown" or v.fault_class is None else v.fault_class
    priority = PRIORITY[row][1 if high else 0]
    reasons = []
    if v.trust == "unknown":
        reasons.append(f"тип неисправности не установлен (уверенность {_fmt(conf)}"
                       + (", запись с помехами)" if quality == "warning" else ")"))
    else:
        cls_word = {"A": "опасная неисправность", "B": "серьёзная неисправность", "C": "неисправность под наблюдение"}
        reasons.append(f"{code} «{v.anomaly_title or code}» — {cls_word.get(v.fault_class, 'неисправность')}"
                       f" (класс {v.fault_class})")
    reasons.append(f"оценка отклонения {_fmt(score)} — " + ("высокая" if high else "умеренная"))
    if len(v.trend) >= 2 and v.trend[-1] - v.trend[-2] >= TREND_DELTA - 1e-9:
        priority = _bump(priority, 1)
        reasons.append("растёт: " + " → ".join(_fmt(x) for x in v.trend))

    # Step 4: instruction in THIS engine's manuals and the ticket.
    c = faults.cell(engine_model, code) if code else None
    v.instruction = bool(c and c["instruction"])
    v.instruction_note = (c or {}).get("note", "")
    v.entry_pages = faults.entry_pages(engine_model, code) if v.instruction else []
    if c and c.get("stop"):
        v.stop_pages = [{"doc": p["doc"], "page": p["page"]} for p in c["stop"]]
        priority = "high"
        reasons.append("руководство велит остановить двигатель")
    v.priority = priority
    text = "; ".join(reasons)
    v.why = f"Приоритет: {priority}. " + text[:1].upper() + text[1:] + "."

    if v.trust == "unknown":
        # Below 0.50 the fault type is not established: no ticket, record again (R-18, variant A).
        v.ticket_allowed = False
        v.ticket_note = (f"уверенность {_fmt(conf)} ниже порога {_fmt(PROBABLE)}: тип неисправности не "
                         "установлен, заявка не оформляется — повтори запись")
        v.advice = (f"Тип неисправности не установлен (уверенность {_fmt(conf)} — ниже {_fmt(PROBABLE)}). "
                    "Повтори запись; заявку по этой проверке не оформляем.")
    elif not v.instruction:
        v.ticket_allowed = False
        v.ticket_note = (f"в руководствах {engine_model} инструкции по {code} нет"
                         + (f" ({v.instruction_note})" if v.instruction_note else "")
                         + " — заявка с работами по руководству не оформляется, нужна дефектовка")
        v.advice = (f"Инструкции в руководстве нет — направь машину на дефектовку {WHEN[priority]}, "
                    "чтобы выяснить источник звука. Текст рекомендации — ниже.")
        v.referral = _referral(v)
    else:
        v.ticket_allowed = True
        v.ticket_note = "заявка — по команде механика"
        if v.stop_pages:
            v.advice = "В рейс не выпускай, двигатель не запускай до устранения: руководство велит остановить двигатель."
        else:
            v.advice = ADVICE[priority]
    if quality == "warning":
        v.advice = ("Запись с помехами — " + v.advice[:1].lower() + v.advice[1:] if v.trust == "unknown" else
                    "Запись с помехами — результат может быть неточным, лучше повторить запись. " + v.advice)
        if v.ticket_allowed:
            v.ticket_note += "; запись с помехами — отправка только кнопкой «Отправить» после предупреждения"
    return v


def _referral(v: Verdict) -> str:
    """The defect-inspection recommendation the mechanic copies when the manual has no instruction
    (or the type does not fit the engine)."""
    noise = ", запись с помехами" if v.signal_quality == "warning" else ""
    if v.branch == "mismatch":
        return "\n".join([
            "Рекомендация: повторная проверка или дефектовка",
            f"Машина {v.vehicle_id}, двигатель {v.engine_model} (по карточке машины).",
            f"Акустическая проверка {v.session_id}: модель указала тип {v.anomaly_type} «{v.anomaly_title or v.anomaly_type}», "
            f"оценка отклонения {_fmt(v.anomaly_score)}, уверенность {_fmt(v.confidence)}{noise}"
            f"{', модель ' + v.model_version if v.model_version else ''}.",
            f"Этот тип не подходит двигателю {v.engine_model}: {v.instruction_note}. Это ошибка модели, диагноз не ставится.",
            *( [f"Признаки: {v.symptoms.rstrip('.')}."] if v.symptoms else [] ),
            "Прошу повторить проверку; если посторонний звук останется — провести дефектовку и установить его источник.",
            "Заявка в ТОиР до уточнения не оформлена."])
    lines = [
        "Рекомендация на дефектовку",
        f"Машина {v.vehicle_id}, двигатель {v.engine_model}.",
        f"Акустическая проверка {v.session_id}: {v.anomaly_type} «{v.anomaly_title or v.anomaly_type}», "
        f"оценка отклонения {_fmt(v.anomaly_score)}, уверенность {_fmt(v.confidence)}{noise}"
        f"{', модель ' + v.model_version if v.model_version else ''}.",
    ]
    if v.symptoms:
        lines.append(f"Признаки: {v.symptoms.rstrip('.')}.")
    if len(v.trend) >= 2:
        lines.append("Оценка по этому коду: " + " → ".join(_fmt(x) for x in v.trend) + ".")
    lines.append(f"Приоритет: {v.priority} — {MEANING[v.priority]}.")
    lines.append(f"В руководствах {v.engine_model} инструкции по этому типу неисправности нет"
                 + (f" ({v.instruction_note})" if v.instruction_note else "")
                 + ", поэтому заявка с работами по руководству не оформлена.")
    lines.append("Прошу провести дефектовку узла и установить источник звука.")
    return "\n".join(lines)


def can_go(v: Verdict) -> str:
    """#34 №5: «Можно ехать?» answered at once from the verdict, no model — the same decision as
    the card's plate (in the mechanic's words, no codes). A noisy record and a growing deviation
    add what to do about them; they never turn «нельзя» into «можно» (owner 27.11)."""
    title = (v.anomaly_title or "").strip().lower()
    noisy = v.signal_quality == "warning"
    t = v.trend or []
    grows = len(t) >= 2 and t[-1] - t[-2] >= TREND_DELTA - 1e-9   # m6: the same threshold as the priority step
    growth = f"отклонение растёт ({_fmt(t[-2])} → {_fmt(t[-1])})" if grows else ""
    if v.branch == "anomaly":
        what = ("похоже на " + title) if title else "неисправность"
        if v.stop_pages or v.priority == "high":
            out = ("Нет, в рейс не выпускай и двигатель не запускай до устранения: руководство велит "
                   f"остановить двигатель{f' ({title})' if title else ''}. Поставь машину на дефектовку."
                   if v.stop_pages else
                   f"Нет, в рейс не выпускай: {what} — высокий приоритет. Сначала дефектовка, потом решение о выпуске.")
            if growth:
                out += f" И {growth}."
            if noisy:
                out += (" Запись была с помехами — повтори её на посту; пока новой проверки нет, "
                        "решение то же: не выпускать.")
            return out
        rest = ("до ближайшего ТО — под наблюдением, на ТО — дефектовка узла" if v.priority == "medium"
                else "узел проверь на следующей проверке")
        out = (f"Да, в рейс можно: {what} — {'средний' if v.priority == 'medium' else 'низкий'} "
               f"приоритет, выезду не мешает; {rest}.")
        if growth:
            out += f" Но {growth} — не тяни с дефектовкой до планового срока."
        if noisy:
            out += " Запись была с помехами — повтори её при первой возможности, результат может быть неточным."
        return out
    if v.branch == "normal":
        return ("Да, можно: проверка в норме." +
                (" Но повтори проверку раньше обычного срока." if v.recheck_early else "") +
                (" Запись была с помехами — повтори её при первой возможности." if noisy else ""))
    if v.branch == "mismatch":
        return ("По этой проверке решения нет: модель назвала неисправность, которой у этого двигателя "
                "не бывает. Повтори проверку; если посторонний звук останется — на дефектовку.")
    return "По этой проверке решения нет: запись не удалась. Повтори запись на посту и смотри новый результат."
