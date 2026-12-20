"""Продолжение диалога после справочного уточнения."""

import re
import time
from collections import OrderedDict
from dataclasses import dataclass

from query_processing import (
    ABBREVIATIONS, DORM_PRIORITY_QUESTION, is_dormitory_query, normalize_short_query,
)


CLARIFY_DEAN = "Уточните, пожалуйста, свой институт или факультет — тогда смогу подсказать адрес деканата."
UNKNOWN_FACULTY = "Я не распознал сокращение. Напишите полное название института или факультета."
DEAN_LOCATION = re.compile(
    r"(?:где (?:находится |расположен[ао]? )?(?:деканат|дирекция)|адрес (?:деканата|дирекции))"
    r"(?:\s+(.+))?"
)
DEPARTMENTS = {
    alias: detail.rsplit(" (", 1)
    for alias, detail in ABBREVIATIONS.items()
    if detail.startswith(("институт ", "факультет "))
}
ALIAS_LOOKUP = {
    name: alias
    for alias, (title, _) in DEPARTMENTS.items()
    for name in (alias, title.casefold())
}


def normalize_label(text):
    return " ".join(text.casefold().replace("ё", "е").strip(" «»\".!?:,").split())


def dean_location_subject(text):
    """Return whether this is a location question and the recognized unit."""
    match = DEAN_LOCATION.fullmatch(normalize_label(text))
    if not match:
        return False, None
    subject = re.sub(r" (?:в )?мгту$", "", match[1] or "").strip()
    return True, ALIAS_LOOKUP.get(subject)


def dean_address_fact(question, chunks):
    """Resolve only the address in the exact institute/faculty card."""
    _, alias = dean_location_subject(question)
    if not alias:
        return None
    title, official_alias = DEPARTMENTS[alias]
    official_alias = official_alias.removesuffix(")")
    field = "Адрес деканата" if title.startswith("факультет") else "Адрес дирекции"
    addresses = {}
    director_offices = {}
    for chunk in chunks:
        heading, _, body = chunk["text"].partition("\n")
        if not chunk.get("source") or normalize_label(heading).split(" — ")[0] != title:
            continue
        match = re.search(rf"(?m)^{field}:[ \t]*([^\n]+)", body)
        if match:
            addresses.setdefault(match[1].strip().rstrip("."), chunk)
        if field == "Адрес дирекции":
            director_office = re.search(r"(?m)^Кабинет директора:[ \t]*([^\n]+)", body)
            if director_office:
                director_offices.setdefault(director_office[1].strip().rstrip("."), chunk)
    if len(addresses) == 1:
        address, chunk = next(iter(addresses.items()))
        return f"{field} {official_alias}: {address}.", chunk
    if not addresses and len(director_offices) == 1:
        address, chunk = next(iter(director_offices.items()))
        return f"Кабинет директора {official_alias}: {address}.", chunk
    return None


SCHOLARSHIP_TYPE = r"\b(?:гас|гсс|пгас|академическ\w*|социальн\w*|повышенн\w*)\b"
SCHOLARSHIP_LEVEL = r"\b(?:во|спо|высш\w*|колледж\w*|бакалавриат\w*|специалитет\w*|аспирантур\w*)\b"
SCHOLARSHIP_AMOUNT = r"\b(?:сколько|размер\w*|сумм\w*|будет)\b"
SCHOLARSHIP_WORD = r"\b(?:стипенди\w*|гас|гсс|пгас)\b"
EDUCATION_REPLIES = {"во": "ВО", "высшее образование": "ВО", "спо": "СПО",
                     "среднее профессиональное образование": "СПО", "колледж": "СПО"}
SCHOLARSHIP_REPLIES = {
    "гас": "ГАС", "академическая": "ГАС", "гсс": "ГСС", "социальная": "ГСС",
    "пгас": "ПГАС", "повышенная": "ПГАС",
}
DORM_FORM_REPLIES = {
    "очно": "очная", "очная": "очная",
    "заочно": "заочная", "заочная": "заочная", "зачоно": "заочная",
}
DORM_TYPE_REPLIES = {
    "обычное": "обычное общежитие", "обычное общежитие": "обычное общежитие",
    "дом студента": "Дом студента № 6", "дом студента № 6": "Дом студента № 6",
}
DORM_NUMBER_SIX = re.compile(r"(?:общежити[ея]\s*)?(?:№\s*|номер\s+)?6(?:-е|-й)?")
DORM_TYPE_QUESTION = "Вас интересует обычное общежитие или Дом студента № 6?"
HOUSE_ROOM_QUESTION = (
    "Какой вариант комнаты в Доме студента вы рассматриваете "
    "(количество мест и площадь)? От этого зависит тариф."
)
ROOM_CAPACITY = re.compile(r"\b(\d+)\s*мест\w*\b")
ROOM_AREA = re.compile(r"\b(\d+)(?:\s*[-–—]\s*(\d+))?\s*(?:кв\.?\s*м\b|м²|м2\b)")
ROOM_COUNT = re.compile(r"\b(\d+)\s*комнат\w*\b")
BED_COUNT = re.compile(r"\b(\d+)\s*койко[-\s]мест\w*\b")


def scholarship_clarification(question):
    label = normalize_label(normalize_short_query(question))
    if dormitory_price_request(label):
        return None
    if not (re.search(SCHOLARSHIP_WORD, label) and re.search(SCHOLARSHIP_AMOUNT, label)):
        return None
    if re.search(r"\b(?:выплат\w*|выплач\w*|перечисл\w*|пришл\w*|дат\w*|числ\w*)\b", label):
        return None
    missing = []
    if not re.search(SCHOLARSHIP_TYPE, label):
        missing.append("какая именно стипендия вас интересует (ГАС, ГСС или ПГАС)")
    if not re.search(SCHOLARSHIP_LEVEL, label):
        missing.append("обучаетесь ли вы на уровне ВО или СПО")
    return "Уточните, пожалуйста: " + " и ".join(missing) + "?" if missing else None


def scholarship_amount_query(question):
    query = normalize_label(normalize_short_query(question))
    query = re.sub(r"[?.!]?\s+уровень образования:\s*", " для ", query)
    query = re.sub(r"[?.!]?\s+вид стипендии:\s*(гас|гсс|пгас)\b", r" (\1)", query)
    return query


def scholarship_base_fact(question, chunks):
    query = scholarship_amount_query(question)
    query = re.sub(r"\s+без\s+(?:уральского\s+)?(?:коэффициента|коэффа|коэфа)$", "", query)
    if shorthand := re.fullmatch(r"(сколько|размер) (гас|гсс) (во|спо)|(гас|гсс) (во|спо) (?:сколько|размер)", query):
        query = f"сколько {shorthand[2] or shorthand[4]} в {shorthand[3] or shorthand[5]}"
    query = re.sub(r"^(сколько (?:будет )?|размер )социальн(?:ая|ой) стипенди[яи] ", r"\1гсс ", query)
    match = re.fullmatch(
        r"(?:сколько (?:будет )?|(?:базовый )?размер )"
        r"(?:(гас|гсс) (?:в|для) (во|спо)|стипенди[яи] (?:в|для) (во|спо) \((гас|гсс)\)"
        r"|стипенди[яи] \((гас|гсс)\) для (во|спо))",
        query,
    )
    if not match:
        return None
    kind = (match[1] or match[4] or match[5]).upper()
    level = (match[2] or match[3] or match[6]).upper()
    amounts = {}
    for chunk in chunks:
        if not chunk.get("source"):
            continue
        body = chunk["text"]
        if kind == "ГАС" and body.startswith(f"Размер ГАС без уральского коэффициента.\nУровень: {level}\n"):
            amount = re.search(r"(?m)^Базовая: (\d[\d ]*) ₽$", body)
        elif kind == "ГСС" and body.startswith("Размер ГСС\nБазовые суммы без уральского коэффициента"):
            amount = re.search(rf"\b{level} — (\d[\d ]*) ₽", body.splitlines()[1])
        else:
            continue
        if amount:
            amounts.setdefault(amount[1], chunk)
    if len(amounts) != 1:
        return None
    amount, chunk = next(iter(amounts.items()))
    return f"Базовый размер {kind} для студентов {level} — {amount} ₽ без уральского коэффициента.", chunk


def dormitory_price_request(question):
    query = normalize_label(normalize_short_query(question))
    asks_price = re.search(
        r"\b(?:денег|стоимост\w*|стоит|цен\w*|тариф\w*|оплат\w*|плат\w*)\b"
        r"|\bсколько\s+(?:за\s+)?(?:проживание|общежити\w*)\b", query,
    )
    asks_price = asks_price or (
        query.endswith(" сколько")
        and re.search(r"\b(?:обычн\w*|очн\w*|заочн\w*)\b", query)
        and not re.search(r"\bмест\w*\b", query)
    )
    other_request = re.search(
        r"\b(?:интернет\w*|парковк\w*|штраф\w*|пени|задолженност\w*|срок\w*|"
        r"телефон\w*|позвон\w*)\b|" + DORM_PRIORITY_QUESTION,
        query,
    )
    if not asks_price or other_request or not is_dormitory_query(query):
        return None

    house = r"(?:дом(?:е|а|у|ом)?\s+студент(?:а|ов)|общежити\w*\s*№?\s*6\b)"
    ordinary = re.search(r"\bобычн\w*\s+общежити\w*\b|\b(?:не(?:\s+в)?|кроме)\s+[«\"]?" + house, query)
    kind = "ordinary" if ordinary else "house" if re.search(house, query) else None
    return query, kind


def dormitory_price_conditions(question):
    request = dormitory_price_request(question)
    if request is None:
        return (), None
    query, kind = request
    if kind == "house":
        if not ROOM_CAPACITY.search(query) or not ROOM_AREA.search(query):
            return (), HOUSE_ROOM_QUESTION
        return (), None

    ordinary = kind == "ordinary"
    if re.search(r"\b(?:льгот\w*|гсс|абитуриент\w*)\b|социальн\w*\s+стипенди\w*", query):
        return (), None
    study_forms = tuple(form for form in ("очн", "заочн") if re.search(rf"\b{form}\w*\b", query))
    if not study_forms:
        clarification = "Вы учитесь очно или заочно?"
        if not ordinary:
            clarification += " " + DORM_TYPE_QUESTION
        return (), clarification
    if not ordinary and re.search(r"\b(?:мне|меня|буду|планирую)\b", query):
        return study_forms, DORM_TYPE_QUESTION
    return study_forms, None


@dataclass(frozen=True)
class PendingQuestion:
    kind: str
    question: str


class Dialogue:
    """Limited per-sender state, committed after VK acknowledges the answer."""

    def __init__(self, ttl=300, capacity=256, clock=time.monotonic):
        self.ttl = ttl
        self.capacity = capacity
        self.clock = clock
        self.pending = OrderedDict()

    def resolve(self, key, text):
        question = (text or "").strip()
        label = normalize_label(question)
        is_dean, subject = dean_location_subject(question)
        if is_dean:
            if subject:
                return question, None, None
            return question, CLARIFY_DEAN, PendingQuestion("dean", question)
        if clarification := scholarship_clarification(question):
            return question, clarification, PendingQuestion("scholarship", question)
        if clarification := dormitory_price_conditions(question)[1]:
            return question, clarification, PendingQuestion("dormitory", question)

        entry = self.pending.get(key)
        if entry is None or entry[0] <= self.clock():
            return question, None, None
        pending = entry[1]
        if label in {"отмена", "/cancel"}:
            return question, "Уточнение отменено.", None

        if pending.kind == "scholarship":
            level = EDUCATION_REPLIES.get(label)
            kind = SCHOLARSHIP_REPLIES.get(label)
            if level is None and kind is None:
                return question, None, None
            updated = pending.question
            if level:
                updated = re.sub(r"\s+Уровень образования: (?:ВО|СПО)\.$", "", updated)
                updated += f" Уровень образования: {level}."
            if kind:
                updated = re.sub(r"\s+Вид стипендии: (?:ГАС|ГСС|ПГАС)\.$", "", updated)
                updated += f" Вид стипендии: {kind}."
            next_question = scholarship_clarification(updated)
            return updated, next_question, PendingQuestion("scholarship", updated) if next_question else None

        if pending.kind == "dormitory":
            awaiting = dormitory_price_conditions(pending.question)[1] or ""
            parts = [normalize_label(part) for part in re.split(r"[,.;]|\s+и\s+", question)]
            if DORM_TYPE_QUESTION in awaiting:
                parts = ["дом студента" if DORM_NUMBER_SIX.fullmatch(part) else part for part in parts]
            forms = {DORM_FORM_REPLIES[part] for part in parts if part in DORM_FORM_REPLIES}
            types = {DORM_TYPE_REPLIES[part] for part in parts if part in DORM_TYPE_REPLIES}
            room = re.match(r"(?:(?:площадь|мест)\s+)?\d", label) and any(
                pattern.search(label) for pattern in (ROOM_CAPACITY, ROOM_AREA, ROOM_COUNT, BED_COUNT)
            )
            if room and awaiting == HOUSE_ROOM_QUESTION:
                updated = f"{pending.question} Параметры комнаты: {question}."
            elif forms or types:
                details = " ".join(sorted(forms | types))
                updated = f"{pending.question} Условия проживания: {details}."
            elif awaiting and re.fullmatch(r"(?:№\s*|номер\s+)?\d+", label):
                return question, awaiting, pending
            else:
                return question, None, None
            next_question = dormitory_price_conditions(updated)[1]
            return updated, next_question, PendingQuestion("dormitory", updated) if next_question else None

        selection = re.sub(r"^(?:я из |я учусь в |имею в виду )", "", label)
        alias = ALIAS_LOOKUP.get(selection)
        if alias:
            name, official_alias = DEPARTMENTS[alias]
            office = "деканат" if name.startswith("факультет") else "дирекция"
            return f"Где находится {office} {official_alias.removesuffix(')')}?", None, None
        if re.fullmatch(r"[а-я]{3,12}", selection) and selection not in {"спасибо", "привет", "начать"}:
            return question, UNKNOWN_FACULTY, pending
        return question, None, None

    def remember(self, key, pending):
        self.pending.pop(key, None)
        if pending is not None:
            self.pending[key] = (self.clock() + self.ttl, pending)
        while len(self.pending) > self.capacity:
            self.pending.popitem(last=False)
