"""Распознавание вопросов об обозначениях после номера аудитории."""

import re


def requested_room_suffix(question):
    has_room = re.search(r"\b(?:аудитори\w*|кабинет\w*|номер\w*|расписани\w*)\b", question, re.IGNORECASE)
    asks_meaning = re.search(r"\b(?:знач\w*|означ\w*|расшифр\w*|обознач\w*|поним\w*)\b", question, re.IGNORECASE)
    if not (has_room and asks_meaning):
        return None
    match = re.search(
        r"\b(?:букв\w*|суффикс\w*|символ\w*)\s+[«„“\"']?([А-Яа-яЁё])\b",
        question, re.IGNORECASE,
    )
    if match is None:
        match = re.search(r"[«„“\"']([А-Яа-яЁё])[»”“\"']", question)
    return match.group(1) if match else None


def room_suffix_meaning(symbol, text):
    """Берёт точное, регистрозависимое соответствие из пояснения в базе."""
    match = re.search(rf"«{re.escape(symbol)}»\s*[-–—]\s*([^;.\n]+)", text)
    return match.group(1).strip() if match else None
