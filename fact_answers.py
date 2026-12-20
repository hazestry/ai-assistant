"""Прямые ответы и однофрагментный контекст для узких справочных вопросов."""
import re
from query_processing import (
    ABBREVIATIONS, DORM_CAPACITY_QUESTION, DORM_VACANCY_QUESTION, dormitory_card_number,
    normalize_query, normalize_short_query, requested_dorm_number,
)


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
    r"(?:(?:где|как) (?:мне )?(?:посмотреть |найти )?расписание (?:пар|занятий)"
    r"|расписание (?:пар|занятий) где(?: посмотреть)?)"
    r"(?: своей группы)?(?: без входа на портал)?"
)
EXAM_SCHEDULE_QUESTION = r"(?:(?:где|как) (?:посмотреть |найти )?)?расписание экзаменов(?: мгту)?"


def _question_text(question):
    return " ".join(question.casefold().replace("ё", "е").strip(" ?.!").split())


CERTIFICATE_OVERVIEW = re.compile(
    r"(?:(?:перечисли(?:те)? (?:виды )?|список (?:видов )?)справок|"
    r"какие (?:(?:виды|типы) справок|справки)"
    r"(?: (?:можно|могу|может студент) (?:получить|заказать|оформить|взять)"
    r"| (?:выдает|дает) (?:мгту|центр единого окна))?)"
    r"(?: (?:студенту|в мгту|в университете|в центре единого окна))?"
)
CERTIFICATE_RECORDS = (
    ("2_3_001", "Справка об обучении (с места учёбы)", "FAQ МГТУ"),
    ("2_3_002", "Справка о доходах", "FAQ МГТУ"),
    ("2_3_004", "Справка-вызов на сессию", "Порядок аттестации МГТУ"),
    ("2_3_005", "Справка о периоде обучения (например, для перевода)", "Порядок перевода МГТУ"),
)


def certificate_overview(question, chunks):
    q = re.sub(r"^подскажите[, ]+", "", _question_text(question))
    if not CERTIFICATE_OVERVIEW.fullmatch(q):
        return None
    records = {c.get("chunk_id"): c for c in chunks if c.get("section") == "2.3" and c.get("source")}
    labels = []
    sources = {}
    for cid, label, title in CERTIFICATE_RECORDS:
        if cid not in records:
            continue
        link = records[cid]["source"]
        labels.append(label)
        sources.setdefault(link, {"title": title, "source": link, "chunk_id": cid})
    if not labels:
        return None
    text = "В базе МГТУ описаны такие справки:\n" + "\n".join(f"• {label}" for label in labels)
    if {"2_3_001", "2_3_002"} <= records.keys():
        text += ("\n\nСправки об обучении и о доходах можно заказать через сервис единого окна "
                 "на Образовательном портале или лично в Центре единого окна.")
    return {"answer": text, "raw_answer": text, "status": "answered",
            "sources": list(sources.values()), "source_limit": 3}


def schedule_fact(question, chunks):
    query = _question_text(normalize_short_query(question))
    exams = re.fullmatch(EXAM_SCHEDULE_QUESTION, query)
    if not exams and not re.fullmatch(SCHEDULE_QUESTION, query):
        return None
    for chunk in chunks:
        link = chunk.get("source", "")
        text = chunk.get("text", "")
        if exams:
            if (link == "https://newlms.magtu.ru/report/magtu_timetable_exams/"
                    and "Расписание экзаменов" in text and "Войдите на Образовательный портал" in text):
                return "Войдите на Образовательный портал и откройте отчёт «Расписание экзаменов». Проверьте свою группу.", chunk
        elif (link.rstrip("/") == "https://timetable.magtu.ru"
              and "Группа или имя преподавателя" in text and "без авторизации" in text):
            return (
                f"Откройте {link} и введите шифр группы в поле "
                "«Группа или имя преподавателя». Вход на портал не нужен.",
                chunk,
            )
    return None



DEPARTMENT_ADDRESS_QUESTION = re.compile(
    r"(?:где (?:находится |расположена )?|адрес |по какому адресу (?:находится |расположена )?)"
    r"кафедр[аы]\s+(.+)"
)
BELORETSK_LOCATION = re.compile(
    r"\s+(?:в\s+белорецке|в\s+белорецком филиале|белорецкого филиала)(?: мгту)?$"
)


def numeric_request_clarification(question):
    if re.fullmatch(r"(?:№\s*)?\d+", _question_text(question)):
        return "Уточните, пожалуйста, что означает этот номер: общежитие, корпус или аудитория?"
    return None


def _department_name(text):
    alias_suffix = r"\s*\([а-яa-z]{2,}\)$"
    name = re.sub(alias_suffix, "", _question_text(text).strip(" «»\""))
    return re.sub(alias_suffix, "", _question_text(normalize_query(name)))


def department_address_result(question, chunks):
    """Answer simple department address queries using only matching cards."""
    match = DEPARTMENT_ADDRESS_QUESTION.fullmatch(_question_text(question))
    if not match:
        return None
    subject = match[1]
    if re.search(r"\b(?:телефон\w*|график\w*|режим\w*|почта|контакт\w*|заведующ\w*)\b", subject):
        return None
    scope = None
    if campus := BELORETSK_LOCATION.search(subject):
        subject = subject[:campus.start()]
        scope = "белорецкий филиал"
    else:
        title, _, qualifier = subject.rpartition(" в ")
        parent = ABBREVIATIONS.get(qualifier, "")
        if title and parent.startswith(("институт ", "факультет ")):
            subject, scope = title, _department_name(parent)
    expected_name = _department_name(re.sub(r"\s+мгту$", "", subject))
    addresses = {}
    for chunk in chunks:
        heading, _, body = chunk.get("text", "").partition("\n")
        if not chunk.get("source") or not heading.casefold().startswith("кафедра "):
            continue
        if _department_name(heading[8:]) != expected_name:
            continue
        if scope:
            affiliation = re.search(r"(?im)^подразделение:[ \t]*([^\n]+)", body)
            if not affiliation or _department_name(re.split(r"\s+[—–]\s+|;", affiliation[1])[0]) != scope:
                continue
        for location in re.finditer(r"(?im)^адрес:[ \t]*([^\n]+)", body):
            address = location[1].strip().rstrip(".")
            addresses.setdefault(_question_text(address), (heading, address, chunk))
    if len(addresses) != 1:
        reply = (
            "У меня нет подтверждённого адреса этой кафедры в указанном подразделении."
            if scope else "У меня нет однозначно подтверждённого адреса этой кафедры. "
            "Если укажете институт или филиал, я смогу проверить точнее."
        )
        return {"answer": reply, "raw_answer": reply, "status": "insufficient_context", "sources": []}
    heading, address, chunk = next(iter(addresses.values()))
    reply = f"{heading} — {address}."
    return {
        "answer": reply,
        "raw_answer": reply,
        "status": "answered",
        "cacheable": True,
        "sources": [{"title": heading, "source": chunk["source"], "chunk_id": chunk.get("chunk_id")}],
    }


def _direct_department_head_address(query, chunks):
    """Resolve the office of a specifically named department head."""
    normalized = normalize_query(query).casefold()

    asks_location = re.search(
        r"\b(?:где|адрес|кабинет|аудитори|куда|сидит)\w*\b",
        normalized,
    )
    asks_head = re.search(
        r"\b(?:заведующ|заведующую|завкафедр)\w*",
        normalized,
    )

    if not asks_location or not asks_head:
        return None

    for chunk in chunks:
        lines = chunk.get("text", "").splitlines()
        if not lines or not chunk.get("source"):
            continue

        heading = lines[0].strip()
        normalized_heading = normalize_query(heading).casefold()

        if not heading.casefold().startswith("кафедра "):
            continue
        department_name = normalized_heading.removeprefix("кафедра ").strip()
        if not department_name or department_name not in normalized:
            continue

        for line in lines[1:]:
            match = re.match(r"Адрес:\s*(.+)", line.strip(), re.I)
            if not match:
                continue

            for part in match.group(1).split(";"):
                if not re.search(r"заведующ", part, re.I):
                    continue

                address = re.split(r"\s+[—–]\s+", part, maxsplit=1)[0].strip()
                if address:
                    return (
                        f"Заведующая кафедрой {heading[8:].strip()}: "
                        f"{address}.",
                        chunk,
                    )
    return None


def dormitory_directory_fact(query, chunks):
    """Resolve a name or the total capacity from the exact dormitory card."""
    text = normalize_short_query(query).casefold()
    if re.search(r"\b(?:телефон\w*|адрес\w*|час\w*|режим\w*|почт\w*|контакт\w*|стать|жалоб\w*)\b", text):
        return None
    capacity = bool(re.search(DORM_CAPACITY_QUESTION, text))
    if capacity and re.search(DORM_VACANCY_QUESTION, text):
        return None
    if not capacity and not re.search(r"\bкомендант\w*\b", text):
        return None
    dorm_number = requested_dorm_number(text)
    if dorm_number is None:
        return None
    field = (r"Количество мест для проживания\s*[–—:-]\s*(\d+)" if capacity else r"Комендант:\s*(.+)")
    matches = {}
    for chunk in chunks:
        lines = chunk.get("text", "").splitlines()
        if not lines or not chunk.get("source") or dormitory_card_number(lines[0]) != dorm_number:
            continue
        for line in lines[1:]:
            if match := re.fullmatch(field, line.strip().rstrip("."), re.I):
                matches.setdefault(match[1], chunk)
    if len(matches) != 1:
        return None
    value, chunk = next(iter(matches.items()))
    if capacity:
        last_two = int(value) % 100
        if last_two % 10 == 1 and last_two != 11:
            unit = "место"
        elif last_two % 10 in (2, 3, 4) and not 12 <= last_two <= 14:
            unit = "места"
        else:
            unit = "мест"
        return f"Общая вместимость общежития № {dorm_number} — {value} {unit}.", chunk
    return f"Комендант общежития № {dorm_number} — {value}.", chunk


def _direct_college_certificate_deadline(query, chunks):
    """Resolve the deadline for a certificate after earlier-year expulsion."""
    q = query.casefold()

    asks_certificate = (
        re.search(r"\bсправк\w*\b", q)
        and re.search(r"\bобучени\w*\b", q)
    )
    asks_college = bool(
        re.search(r"\b(?:колледж\w*|спо)\b", q)
    )
    asks_expelled = bool(
        re.search(r"\bотчисл\w*\b", q)
    )
    asks_previous_year = bool(
        re.search(
            r"прошл\w*\s+год|предыдущ\w*\s+год|ранн\w*",
            q,
        )
    )

    asks_deadline = bool(re.search(
        r"\b(?:срок\w*|как долго|сколько (?:дела\w*|готов\w*|ждать|дней)|через сколько|когда)\b",
        q,
    ))
    if not all((
        asks_certificate,
        asks_deadline,
        asks_college,
        asks_expelled,
        asks_previous_year,
    )):
        return None

    for chunk in chunks:
        text = chunk.get("text", "")
        if not chunk.get("source"):
            continue

        match = re.search(
            r"При отчислении в предыдущие годы "
            r"срок составляет до 30 календарных дней "
            r"с момента подачи заявления\.",
            text,
            re.I,
        )
        if match:
            return (
                "При отчислении в предыдущие годы справку "
                "об обучении в колледже выдают в срок "
                "до 30 календарных дней с момента подачи заявления.",
                chunk,
            )

    return None


def find_direct_answer(question, chunks):
    """Вернуть ответ с одним подтверждающим фрагментом при однозначном совпадении."""
    query = _question_text(question)

    for resolver in (
        _direct_college_certificate_deadline,
        dormitory_directory_fact,
        _direct_department_head_address,
    ):
        result = resolver(query, chunks)
        if result is not None:
            return result
    if schedule := schedule_fact(query, chunks):
        return schedule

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
