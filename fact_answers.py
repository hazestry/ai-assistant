"""Прямые ответы и однофрагментный контекст для узких справочных вопросов."""
import re


DIRECTORY_ENTITIES = {
    "library_director": r"\b(?:бик|библиотечно[\s-]+информационн\w*\s+комплекс\w*)\b",
    "campus_director": r"\b(?:студгород\w*|студенческ\w*\s+город(?:ок|ка|ку|ке|ком))\b",
}

DIRECTOR_NAME_QUESTION = r"(?:кто (?:является )?директор(?:ом)?|как зовут директора)"
LIBRARY_HOURS_QUESTION = r"(?:каков график работы|в какие часы работает|какой график работы) директор(?:а)?"
UNIVERSITY = r"(?:\s+(?:мгту|университета))?"
PRACTICE_ADDRESS_QUESTION = (
    r"(?:где (?:расположен|находится)|по какому адресу (?:расположен|находится)) "
    r"отдел практики?(?: мгту| для студентов вуза)?"
)
SCHEDULE_QUESTION = (
    r"(?:где|как) (?:мне )?посмотреть расписание (?:пар|занятий)"
    r"(?: своей группы)?(?: без входа на портал)?"
)


def _question_text(question):
    return " ".join(question.casefold().replace("ё", "е").strip(" ?.!").split())


def find_direct_answer(question, chunks):
    """Вернуть ответ с одним подтверждающим фрагментом при однозначном совпадении."""
    query = _question_text(question)
    if re.fullmatch(SCHEDULE_QUESTION, query):
        for chunk in chunks:
            link = chunk.get("source", "")
            text = chunk["text"]
            if (link.rstrip("/") == "https://timetable.magtu.ru"
                    and "Группа или имя преподавателя" in text
                    and "без авторизации" in text):
                return (
                    f"Откройте {link} и введите шифр группы в поле "
                    "«Группа или имя преподавателя». Вход на портал не нужен.",
                    chunk,
                )
        return None

    for entity, pattern in DIRECTORY_ENTITIES.items():
        entity_query = pattern.removeprefix(r"\b").removesuffix(r"\b")
        if entity == "library_director":
            entity_query += r"(?: \(бик\))?"
        name_question = re.fullmatch(DIRECTOR_NAME_QUESTION + " " + entity_query + UNIVERSITY, query)
        hours_question = (
            entity == "library_director"
            and re.fullmatch(LIBRARY_HOURS_QUESTION + " " + entity_query + UNIVERSITY, query)
        )
        if not (name_question or hours_question):
            continue
        matches = {}
        for chunk in chunks:
            lines = chunk["text"].splitlines()
            if not lines or not chunk.get("source") or not re.search(pattern, lines[0], re.IGNORECASE):
                continue
            for index, line in enumerate(lines[1:], start=1):
                if name_question:
                    field = re.fullmatch(
                        r"Директор:\s*([А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+){2})(?:[,.].*)?",
                        line.strip(),
                    )
                    if (field is None and entity == "campus_director" and index + 1 < len(lines)
                            and re.fullmatch(r"директор студенческого городка", lines[index + 1].strip(), re.IGNORECASE)):
                        field = re.fullmatch(
                            r"([А-ЯЁ][а-яё-]+(?:\s+[А-ЯЁ][а-яё-]+){2})",
                            line.strip(),
                        )
                else:
                    field = re.fullmatch(r"(?:График|Режим) работы:\s*(.+)", line.strip())
                if field:
                    value = field.group(1).rstrip(".").strip()
                    matches.setdefault(value, chunk)
        if len(matches) == 1:
            value, chunk = next(iter(matches.items()))
            label = "Директор" if name_question else "График работы директора БИК"
            return f"{label}: {value}.", chunk
    return None


def compact_fact_context(question, chunks):
    """Сузить контекст, если найден один подтверждённый адрес нужного отдела."""
    if not re.fullmatch(PRACTICE_ADDRESS_QUESTION, _question_text(question)):
        return chunks

    addresses = {}
    for chunk in chunks:
        for line in chunk["text"].splitlines():
            field = re.fullmatch(r"Адрес отдела практики?:\s*(.+)", line.strip(), re.IGNORECASE)
            if field:
                addresses.setdefault(field.group(1).rstrip(".").casefold(), chunk)
    if len(addresses) == 1:
        return [next(iter(addresses.values()))]
    return chunks
