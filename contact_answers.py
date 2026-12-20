"""Conservative rules for published university contacts."""
import re
from query_processing import dormitory_card_number, normalize_short_query, requested_dorm_number

_PRIVATE = r"(?:личн|домашн|частн|персональн|мобильн|сотов)\w*"
_CONTACT = r"(?:телефон\w*|номер\w*|контакт\w*|почт\w*|e-mail|email|мобил\w*)"
_PRIVATE_CONTACT = re.compile(
    rf"\b(?:{_PRIVATE}(?:\s+(?:электронн|мобильн|сотов)\w*)?\s+{_CONTACT}|"
    rf"{_CONTACT}\s+{_PRIVATE})\b"
)
_PHONE_QUESTION = re.compile(r"\b(?:телефон\w*|позвон\w*|дозвон\w*|тел\.)")
_OTHER_REQUEST = re.compile(
    r"\b(?:паспорт\w*|комендант\w*|вахт\w*|директор\w*|адрес\w*|почт\w*|"
    r"график\w*|режим\w*|сколько\s+мест)\b"
)
_PHONE_LINE = re.compile(
    r"^\s*(?:телефон\s*[:—-]\s*)?((?:\+7|8)[ \t]*"
    r"(?:\([0-9]{4}\)|[0-9]{4})[ \t]*[0-9]{2}[- \t]?"
    r"[0-9]{2}[- \t]?[0-9]{2})\s*$",
    re.IGNORECASE,
)
_BIK = r"(?:бик|библиотечно[-\s]+информационн\w*\s+комплекс\w*)"
_BIK_DIRECTOR_PHONE = re.compile(
    r"(?:(?:какой\s+)?(?:рабочий\s+)?(?:телефон|номер(?:\s+телефона)?)\s+(?:у\s+)?директора"
    r"|(?:как\s+)?(?:позвонить|дозвониться)\s+директору"
    r"|как\s+связаться\s+с\s+директором)"
    rf"\s+{_BIK}(?:\s+мгту)?[?.!]*"
)
_BIK_HEADING = re.compile(rf"{_BIK}(?:\s+[—–-]\s+бик)?")


def _bik_director_phone(chunks):
    candidates = {}
    for chunk in chunks:
        source = str(chunk.get("source") or "").strip()
        lines = str(chunk.get("text") or "").strip().splitlines()
        if not source or not lines or not _BIK_HEADING.fullmatch(lines[0].strip().casefold()):
            continue
        if not any(line.strip().casefold().startswith("директор:") for line in lines[1:]):
            continue
        for line in lines[1:]:
            line = line.strip().rstrip(".")
            if not line.casefold().startswith("телефон:"):
                continue
            line = re.sub(r"^телефон:\s*(?=\(\d{4}\))", "Телефон: +7 ", line, flags=re.I)
            match = _PHONE_LINE.fullmatch(line)
            if match:
                digits = re.sub(r"\D", "", match[1])
                candidates.setdefault(digits[1:], chunk)
    if len(candidates) != 1:
        return {
            "answer": "В найденных материалах нет однозначно подтверждённого рабочего телефона директора БИК.",
            "status": "insufficient_context",
            "sources": [],
        }
    digits, chunk = next(iter(candidates.items()))
    number = f"+7 ({digits[:4]}) {digits[4:6]}-{digits[6:8]}-{digits[8:]}"
    return {
        "answer": f"Рабочий телефон директора БИК — {number}.",
        "status": "answered",
        "cacheable": True,
        "sources": [{
            "title": "Библиотечно-информационный комплекс",
            "source": chunk["source"],
            "chunk_id": chunk.get("chunk_id"),
        }],
    }


def check_contact_question(question, chunks):
    """Return a grounded answer for a narrow contact intent, or None."""
    q = " ".join(normalize_short_query(question).casefold().replace("ё", "е").split())
    # If the user explicitly rejects looking up a personal number, don't
    # treat the rejected phrase on its own as the actual request.
    q_without_negation = re.sub(
        rf"\bне\s+{_PRIVATE}\s+{_CONTACT}(?=\s*,?\s*а\s+рабоч\w*)", "", q
    )
    if _PRIVATE_CONTACT.search(q_without_negation):
        return {
            "answer": (
                "Личный номер или другой непубличный контакт я не предоставляю. "
                "Для официального обращения могу помочь найти опубликованный "
                "рабочий контакт подразделения."
            ),
            "status": "insufficient_context",
            "sources": [],
        }

    if _BIK_DIRECTOR_PHONE.fullmatch(q):
        return _bik_director_phone(chunks)

    dorm = requested_dorm_number(q)
    if (dorm is None or not _PHONE_QUESTION.search(q)
            or _OTHER_REQUEST.search(q)):
        return None

    candidates = {}
    for chunk in chunks:
        lines = str(chunk.get("text") or "").strip().splitlines()
        if not lines:
            continue
        if dormitory_card_number(lines[0]) != dorm:
            continue
        # The published KB puts the dorm's main phone on its own line.
        # Do not extract numbers from prose about staff or passport offices.
        for line in lines[1:4]:
            phone = _PHONE_LINE.fullmatch(line)
            if not phone:
                continue
            number = phone.group(1).strip()
            digits = re.sub(r"\D", "", number)
            key = "7" + digits[1:]
            candidates.setdefault(key, (number, chunk))
    if len(candidates) != 1:
        return {
            "answer": (
                f"В найденных материалах нет однозначно подтверждённого "
                f"общего телефона общежития № {dorm}."
            ),
            "status": "insufficient_context",
            "sources": [],
        }
    number, chunk = next(iter(candidates.values()))
    source = str(chunk.get("source") or "").strip()
    return {
        "answer": f"Телефон общежития № {dorm}: {number}.",
        "status": "answered",
        "cacheable": bool(source),
        "sources": ([{
            "title": f"Общежитие № {dorm}",
            "source": source,
            "chunk_id": chunk.get("chunk_id"),
        }] if source else []),
    }
