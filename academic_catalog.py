"""Справочные списки из карточек базы знаний."""
import re

from query_processing import dormitory_card_number

STRUCTURE_URL = "https://www.ojs.magtu.ru/sveden/struct/instituty-fakultety-kafedry.html"
CATALOG_SOURCE = {"title": "Институты, факультеты и кафедры МГТУ", "source": STRUCTURE_URL}
PARENT = re.compile(r"((?:Институт|Факультет) .+?)\s+[—–]\s+([А-ЯЁа-яёA-Za-z]+)")
AFFILIATION = re.compile(r"^Подразделение: ([^;\n]+)", re.M)
LIST = r"(?:(?:покажи(?:те)?|перечисли(?:те)?|назови(?:те)?|дай(?:те)?|пришли(?:те)?) )?"
INSTITUTES = re.compile(
    LIST + r"(?:какие (?:есть )?институты(?: и (?:факультеты|кафедры))?(?: есть)?"
    r"|(?:список )?институтов(?: и (?:факультетов|кафедр))?|институты(?: и (?:факультеты|кафедры))?)"
    r"(?: (?:есть )?(?:в )?(?:мгту|университете|университета))?"
)
DEPARTMENTS = re.compile(
    LIST + r"(?:какие (?:есть )?кафедры(?: есть)?|(?:все )?кафедры|список (?:всех )?кафедр)"
    r"(?: (?:в |у )?(?P<scope>.+))?"
)


def _key(value):
    return " ".join(value.casefold().replace("ё", "е").strip(" ?.!,«»\"").split())


def build_academic_catalog(chunks):
    units, affiliations = {}, []
    for chunk in chunks:
        if chunk.get("section") != "1.1.2" or not chunk.get("source"):
            continue
        heading, _, body = chunk.get("text", "").partition("\n")
        if match := PARENT.fullmatch(heading):
            units.setdefault(_key(match[2]), (match[1], match[2], {}))
        elif heading.startswith("Кафедра ") and (relation := AFFILIATION.search(body)):
            match = PARENT.fullmatch(relation[1].strip().rstrip("."))
            if match:
                affiliations.append((match[1], match[2], heading))
    for name, acronym, heading in affiliations:
        unit = units.get(_key(acronym))
        if unit and _key(unit[0]) == _key(name):
            unit[2].setdefault(_key(heading), heading)
    return units


def answer_academic_catalog(question, catalog):
    q = re.sub(r"^подскажите[, ]+", "", _key(question))
    if not catalog:
        return None

    def result(text, status="answered"):
        return {"answer": text, "raw_answer": text, "status": status,
                "sources": [CATALOG_SOURCE.copy()] if status == "answered" else []}

    if INSTITUTES.fullmatch(q):
        institutes = [f"• {name} ({abbr})" for name, abbr, _ in catalog.values() if name.startswith("Институт ")]
        faculties = [f"• {name} ({abbr})" for name, abbr, _ in catalog.values() if name.startswith("Факультет ")]
        parts = ["В нашей базе есть такие институты МГТУ:\n" + "\n".join(institutes)]
        if faculties and "факультет" in q:
            parts.append("Факультеты в базе:\n" + "\n".join(faculties))
        parts.append("Чтобы посмотреть кафедры, спросите, например: «Какие кафедры в ИЭиАС?»")
        return result("\n\n".join(parts))

    match = DEPARTMENTS.fullmatch(q)
    if not match:
        return None
    scope = _key(match["scope"] or "")
    scope = re.sub(r" (?:мгту|университета)$", "", scope)
    scope = re.sub(r"\s*\([а-яa-z]+\)$", "", scope)
    # Сопоставляем полное название или точную аббревиатуру, без догадок по опечаткам.
    scope = re.sub(r"^(институт|факультет)(?:е|а)\s+", r"\1 ", scope)
    if not scope or scope in {"мгту", "университете", "университета", "институте", "факультете"}:
        return result("Уточните институт или факультет, и я перечислю его кафедры. "
                      "Например: «Какие кафедры в ИЭиАС?»", "clarification")
    for name, abbr, departments in catalog.values():
        if scope in {_key(name), _key(abbr)} and departments:
            text = f"{name} ({abbr}). Кафедры, которые есть в нашей базе:\n"
            return result(text + "\n".join(f"• {department}" for department in departments.values()))
    if re.fullmatch(r"[а-яa-z]{2,12}|(?:институт|факультет) .+", scope):
        return result("Не удалось определить институт или факультет по этому названию. "
                      "Напишите его полностью, пожалуйста.", "clarification")
    return None


DORMITORIES = re.compile(
    LIST + r"(?:какие (?:есть )?общежития(?: есть)?|список общежитий"
    r"|(?:адреса|список и адреса) общежитий|все общежития|общежития)"
    r"(?: (?:мгту|университета|в мгту|в университете))?"
)
DORM_ADDRESS = re.compile(r"^г\. Магнитогорск,\s*(.+\d\s*\.?)[ \t]*$")


def answer_dormitory_catalog(question, chunks):
    q = re.sub(r"^подскажите[, ]+", "", _key(question))
    if not DORMITORIES.fullmatch(q):
        return None
    cards = {}
    for chunk in chunks:
        if chunk.get("section") != "4.2" or not chunk.get("source"):
            continue
        heading, _, body = chunk.get("text", "").partition("\n")
        number = dormitory_card_number(heading)
        address = DORM_ADDRESS.fullmatch(body.split("\n", 1)[0])
        if number is not None and address:
            label = heading.rsplit(" — ", 1)[-1]
            cards.setdefault(number, (label, address[1].rstrip("."), chunk))
    if not cards:
        return None
    lines, sources = [], {}
    for number in sorted(cards):
        label, address, chunk = cards[number]
        lines.append(f"• {label} — {address}")
        link = chunk["source"]
        sources.setdefault(link, {"title": "Общежития МГТУ", "source": link,
                                  "chunk_id": chunk.get("chunk_id")})
    text = ("Общежития МГТУ в Магнитогорске по нашей базе:\n" + "\n".join(lines)
            + "\n\nЕсли нужен телефон или условия заселения, спросите отдельно.")
    return {"answer": text, "raw_answer": text, "status": "answered",
            "sources": list(sources.values())}
