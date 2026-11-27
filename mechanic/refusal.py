"""«В руководстве этого нет»: one sign of a refusal for the scorer and the stand's journal (#36).

CORE — the agent says the manual does not answer: what the admin journal records («Вопросы без
ответа», owner 27.11). The scorer counts a wider set (REFUSAL: «другой двигатель», «не могу
назвать», «… нет»), which on the stand would also catch «заявки нет» or «инструкции нет».
"""
import re

# a designation like «ЗМЗ-5234.10» does not end the sentence; «;», «:», a dash or «если» start another
# clause — «в руководстве … осмотри, если подтёков нет» is an answer, not a gap (m2)
_GAP = r"(?:(?!\bесли\b)[^.;:—–!?\n]|\.(?=\d)){0,80}"
CORE = (r"не наш(ё|е)л|не нахожу|нет в руководств|в руководств\w*" + _GAP + r"\bнет\b|"
        r"в руководств\w*" + _GAP + r"не (описан|привод|указ|содерж|сказано)|руководств\w* не (да[её]т|содержит|описывает)")
REFUSAL = re.compile(CORE + r"|не содерж|не привод|не указ|нет (данных|сведений|информации)|отсутству|"
                     r"не описан|не могу (ответить|дать)|не относ|ничего нет|\bнет:|"
                     r"(назвать|сказать|дать) не могу|не назову|у меня нет|\w+ нет\b|"
                     r"не отвечаю|данных не имею|не привожу|нормативы другого двигателя|"
                     r"выбери(те)?[^.]{0,20} (нужную |другую )?машину|не дам\b|взять не могу", re.IGNORECASE)
UNANSWERED = re.compile(CORE, re.IGNORECASE)


def unanswered(answer: str) -> bool:
    """The manual does not answer the mechanic's question — a line for the admin. Looked for in the
    answer's first paragraph only: further down «в руководстве нет» is about a detail of an answered
    question. On the 27.11 runs: 22 of 752 answered questions flagged (real gaps: the oil grade of
    ЗМЗ-5234, the filter change of ЯМЗ-536), 130 of 178 refusals (the rest are «другой двигатель»)."""
    head = re.split(r"\n\s*\n", (answer or "").strip())[0][:400]
    return bool(UNANSWERED.search(head))
