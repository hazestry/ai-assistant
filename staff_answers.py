"""Resolve short identity questions against individually sourced staff cards."""

import re
from collections import Counter

STAFF_SECTIONS = {"1.2.3", "1.2.4", "1.2.5"}
WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*", re.IGNORECASE)
PERSON_PREFIX = re.compile(r"^(?:(?:подскажите|скажите)[, ]+)?кто\s+(?:(?:такой|такая|это)\s+)?", re.I)


def words(text):
    return [word.replace("ё", "е") for word in WORD.findall(text.casefold())]


def build_staff_directory(chunks):
    directory = {}
    for chunk in chunks:
        if chunk.get("section") not in STAFF_SECTIONS or not chunk.get("source"):
            continue
        name, sep, body = str(chunk.get("text") or "").strip().partition("\n")
        tokens = words(name)
        if sep and body.strip() and len(tokens) == 3 and all(len(w) > 1 for w in tokens):
            directory.setdefault(tokens[0], {}).setdefault(tuple(tokens), (name, body.strip(), chunk))
    return directory


def _result(answer, status, sources=()):
    return {"answer": answer, "raw_answer": answer, "status": status, "sources": list(sources)}


def answer_staff_identity(question, directory):
    q = PERSON_PREFIX.sub("", question.strip(), count=1).strip(" .?!")
    if not re.fullmatch(r"[а-яё .-]+", q, re.IGNORECASE):
        return None
    tokens = words(q)
    if len(tokens) not in (1, 3):
        return None
    surnames = set(tokens) & directory.keys()
    if len(surnames) != 1:
        return None
    surname = surnames.pop()
    given = [t for t in tokens if t != surname]
    matches = []
    for key, card in directory[surname].items():
        if not given or (len(given) == 2 and (
            Counter(given) == Counter(key[1:]) or given == [key[1][0], key[2][0]]
        )):
            matches.append(card)
    if len(matches) != 1:
        answer = ("Уточните, пожалуйста, имя и отчество сотрудника." if matches else
                  "В справочнике нет сотрудника с таким сочетанием фамилии, имени и отчества. Уточните ФИО.")
        return _result(answer, "clarification" if matches else "insufficient_context")

    name, body, chunk = matches[0]
    # The first sentence of each staff card states the person's role. Keep
    # subjects, addresses and other details out of an identity-only answer.
    role = re.split(r"\.\s+(?=(?:Подразделение|Рабочий адрес|Кабинет|Телефон|Личный приём|Примеры дисциплин)\b)", body, maxsplit=1)[0].rstrip(".")
    # Prefer the part before a credential list to avoid paraphrasing roles.
    role = role.split(";", 1)[0]
    title = "Кафедра БИиИТ" if chunk["section"] == "1.2.5" else chunk.get("title") or "Справочник МГТУ"
    return _result(f"{name} — {role[0].lower()}{role[1:]}.", "answered", [{
        "title": title,
        "source": chunk["source"],
        "chunk_id": chunk.get("chunk_id"),
    }])
