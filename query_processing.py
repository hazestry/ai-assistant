import re
from functools import lru_cache

# Признаки задержки выплаты (как в вопросе, так и в документе)
PAYMENT_DELAY_PATTERN = (
    r"\b(?:не\s+(?:приш\w*|поступ\w*|начисл\w*|перечисл\w*|"
    r"выплат\w*|получ\w*)|задерж\w*|невыплат\w*|"
    r"непоступлен\w*)\b"
)



# Словарь университетских сокращений и аббревиатур
ABBREVIATIONS = {

    # Стипендии
    "пгас": "повышенная государственная академическая стипендия (ПГАС)",
    "гас": "государственная академическая стипендия (ГАС)",
    "гсс": "государственная социальная стипендия (ГСС)",

    # Институты и факультеты МГТУ
    "иэиас": "институт энергетики и автоматизированных систем (ИЭиАС)",
    "иго": "институт гуманитарного образования (ИГО)",
    "иммим": "институт металлургии, машиностроения и материалообработки (ИММиМ)",
    "исаии": "институт строительства, архитектуры и искусства (ИСАиИ)",
    "иеис": "институт естествознания и стандартизации (ИЕиС)",
    "ффкисм": "факультет физической культуры и спортивного мастерства (ФФКиСМ)",
    "иэиу": "институт экономики и управления (ИЭиУ)",

    # Кафедры и подразделения
    "втип": "вычислительной техники и программирования (ВТиП)",
    "бииит": "бизнес-информатики и информационных технологий (БИиИТ)",
    "цео": "центр единого окна (ЦЕО)",
    "бик": "библиотечно-информационный комплекс (БИК)",

    # Образовательный процесс
    "во": "высшее образование (ВО)",
    "спо": "среднее профессиональное образование (СПО)",
    "иуп": "индивидуальный учебный план (ИУП)",
    "гиа": "государственная итоговая аттестация (ГИА)",
    "вкр": "выпускная квалификационная работа (ВКР)",

    # Студенческая деятельность
    "сно": "студенческое научное общество (СНО)"
}


# Словарь разговорных выражений
SLANG = {
    "стипуха": "стипендия",
    "стипуху": "стипендию",
    "стипухи": "стипендии",
    "стипа": "стипендия",
    "стипу": "стипендию",
    "матпомощь": "материальная помощь",
    "матпомощи": "материальной помощи",
    "матпомощью": "материальной помощью",
    "общага": "общежитие",
    "общаги": "общежития",
    "общаге": "общежитии",
    "общагу": "общежитие",
    "общагой": "общежитием",
    "общаг": "общежитий",
    "скок": "сколько",
    "скока": "сколько",
    "скоко": "сколько",
    "щас": "сейчас",
    "очница": "очная",
    "заочка": "заочная",
    "заочке": "заочно",
    "соцстипа": "социальная стипендия",
    "завкафедрой": "заведующий кафедрой",
    "зачетка": "зачетная книжка",
    "зачетке": "зачетной книжке",
    "студак": "студенческий билет"
}

_ABBREVIATED_WORDS = {
    "тел": "телефон", "отд": "отдел", "практ": "практики",
    "распис": "расписание", "посм": "посмотреть", "глянуть": "посмотреть",
    "рук": "руководитель", "знач": "значит", "ауд": "аудитории", "каб": "кабинета",
    "кальк": "калькулятор", "кинь": "пришли", "восст": "восстановить",
    "препод": "преподаватель",
}
_SHORT_FORMS = re.compile(r"\b(" + "|".join(SLANG | _ABBREVIATED_WORDS) + r")\b\.?", re.IGNORECASE)
_SHORT_QUERY_SPELLINGS = (
    "общежитие", "общежития", "общежитии", "общежитий",
    "комендант", "коменданта", "коменданту", "стоимость", "вместимость", "телефон",
    "стипендия", "стипендии", "заочно", "очная", "заочная",
    "калькулятор", "расписание", "восстановить", "пароль",
)
_OFFICE_TERM = r"общежити\w*"
_DORM_ORDINALS = (
    r"перв(?:ое|ого|ом|ый|ой)", r"втор(?:ое|ого|ом|ой)", r"трет(?:ье|ьего|ьем|ий|ьей)",
    r"четверт(?:ое|ого|ом|ый|ой)", r"пят(?:ое|ого|ом|ый|ой)", r"шест(?:ое|ого|ом|ой)",
    r"седьм(?:ое|ого|ом|ой)", r"восьм(?:ое|ого|ом|ой)", r"девят(?:ое|ого|ом|ый|ой)",
    r"десят(?:ое|ого|ом|ый|ой)", r"одиннадцат(?:ое|ого|ом|ый|ой)",
)
DORM_NUMBER_PATTERN = re.compile(
    rf"\b{_OFFICE_TERM}\s*(?:номер\s*|№\s*|[нn](?:\.|\s)\s*)?[-–—:]?\s*(\d{{1,3}})\b"
)
_DORM_NUMBER_WORDS = {
    word: number for number, word in enumerate(
        ("один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять", "десять", "одиннадцать"), 1
    )
}
_DORM_NAMED_NUMBER = re.compile(
    rf"\b{_OFFICE_TERM}\s+(?:номер|№)\s*[-–—:]?\s*({'|'.join(_DORM_NUMBER_WORDS)})\b"
)
_DORM_REVERSED_NUMBER = re.compile(rf"\b(\d{{1,3}})(?:-[еяй])?\s+{_OFFICE_TERM}\b")
_DORM_SHORTHAND = re.compile(
    r"\b(?:общ|обж)\.?(?=\s*(?:№\s*|[нn]\.?\s+)?\d)"
    r"|\b(\d{1,3})\s+(?:общ|обж)\b\.?",
    re.I,
)
DORM_CARD_PATTERN = re.compile(
    r"^(?:студенческий городок и общежития\s*[—–-]\s*)?"
    r"общежитие\s*№\s*(\d{1,3})(?:\s+«[^»]+»)?\s*$"
)
DORM_STUDENT_HOUSE = r"\bдом(?:а|е|у|ом)?\s+студент(?:а|ов)\b"
DORM_CAPACITY_QUESTION = r"\b(?:вместимост\w*|(?:сколько|количество|число)\s+(?:всего\s+)?мест)\b"
DORM_VACANCY_QUESTION = (
    r"\b(?:свободн(?:ых|ые)\s+мест\w*|мест\w*\s+(?:остал\w*|свободн\w*)|"
    r"свободно\s+мест|есть\s+места)\b"
)
DORM_PRIORITY_QUESTION = (
    r"\b(?:первоочеред\w*|внеочеред\w*|первым\s+засел\w*|"
    r"бесплатн\w*|без\s+(?:взимания\s+)?платы)\b"
)


def is_dormitory_query(question):
    text = normalize_short_query(question).casefold()
    return bool(re.search(rf"\b{_OFFICE_TERM}\b|{DORM_STUDENT_HOUSE}", text))


def _one_edit_away(word, candidate):
    if len(word) == len(candidate):
        differences = [pos for pos, pair in enumerate(zip(word, candidate)) if pair[0] != pair[1]]
        if len(differences) == 1:
            return True
        if len(differences) == 2:
            a, b = differences
            return b == a + 1 and word[a] == candidate[b] and word[b] == candidate[a]
        return False
    if abs(len(word) - len(candidate)) != 1:
        return False
    shorter, longer = sorted((word, candidate), key=len)
    pos = next((i for i, letter in enumerate(shorter) if letter != longer[i]), len(shorter))
    return shorter[pos:] == longer[pos+1:]


@lru_cache(maxsize=4096)
def _correct_short_word(word):
    if word in _SHORT_QUERY_SPELLINGS or len(word) < 5:
        return word
    choices = {option for option in _SHORT_QUERY_SPELLINGS if _one_edit_away(word, option)}
    return next(iter(choices)) if len(choices) == 1 else word


def normalize_short_query(query):
    """Normalize colloquial forms and unambiguous typos in a small vocabulary."""
    query = _SHORT_FORMS.sub(
        lambda m: _ABBREVIATED_WORDS[m[1].casefold()] if m[1].casefold() in _ABBREVIATED_WORDS
        else SLANG[m[1].casefold()] + ("." if m[0].endswith(".") else ""),
        query,
    )
    query = re.sub(r"[а-яё]{5,}", lambda m: (
        corrected if (corrected := _correct_short_word(m[0].casefold())) != m[0].casefold() else m[0]
    ), query, flags=re.IGNORECASE)
    query = re.sub(r"\bна очке\b", "очно", query, flags=re.I)
    query = re.sub(r"\bсоц\.?\s+стип\w*\b", "социальной стипендии", query, flags=re.I)
    query = re.sub(r"\b(?:обр|образ)\.?\s+(портал\w*)\b", r"образовательного \1", query, flags=re.I)
    query = re.sub(r"\bместa\b", "места", query, flags=re.I)
    for acronym in ("сно", "квн", "бик"):
        dotted = r"\.\s*".join(acronym)
        query = re.sub(rf"\b{dotted}\b\.?", acronym, query, flags=re.I)
    if re.search(r"\b(?:комендант\w*|телефон\w*|вместимост\w*|мест\w*)\b", query, re.I):
        query = _DORM_SHORTHAND.sub(
            lambda m: f"{m[1]} общежитие" if m[1] else "общежитие ", query,
        )
    return query


def requested_dorm_number(query):
    text = normalize_short_query(query).casefold().replace("ё", "е")
    references = list(DORM_NUMBER_PATTERN.finditer(text))
    if any(re.match(r"\s*(?:[,/\-–—]|и\b|или\b)\s*№?\s*\d", text[m.end():]) for m in references):
        return None
    numbers = {int(m[1]) for m in references}
    numbers.update(_DORM_NUMBER_WORDS[m[1]] for m in _DORM_NAMED_NUMBER.finditer(text))
    if not numbers and re.search(r"\b(?:комендант\w*|телефон\w*|вместимост\w*)\b", text):
        numbers.update(int(m[1]) for m in _DORM_REVERSED_NUMBER.finditer(text))
    for number, ordinal in enumerate(_DORM_ORDINALS, 1):
        if re.search(rf"\b(?:{ordinal}\s+{_OFFICE_TERM}|{_OFFICE_TERM}\s+{ordinal})\b", text):
            numbers.add(number)
    if re.search(DORM_STUDENT_HOUSE, text):
        numbers.add(6)
    return next(iter(numbers)) if len(numbers) == 1 else None


def dormitory_card_number(heading):
    match = DORM_CARD_PATTERN.fullmatch(heading.strip().casefold())
    return int(match[1]) if match else None


# Нормализация пользовательского запроса
def normalize_query(query):

    # Убираем лишние пробелы
    query = normalize_short_query(" ".join(query.split()))

    # Раскрываем аббревиатуры,
    # сохраняя исходное сокращение
    for abbreviation, replacement in ABBREVIATIONS.items():

        # ВО раскрываем только в верхнем регистре,
        # чтобы не заменять обычный предлог «во»
        flags = 0 if abbreviation == "во" else re.IGNORECASE
        pattern = "ВО" if abbreviation == "во" else abbreviation

        query = re.sub(
            rf"\b{re.escape(pattern)}\b",
            replacement,
            query,
            flags=flags
        )

    return query


# Проверка работы нормализации
if __name__ == "__main__":

    questions = [
        "Не пришла стипуха, кому писать?",
        "Где подать документы на ПГАС?",
        "Куда идти за матпомощью?",
        "Где находится ЦЕО?",
        "Кто директор ИЭиАС?",
        "Где сидит завкафедрой ВТиП?",
        "Сколько стоит проживание в общаге?",
        "Во сколько начинается третья пара?",

        # Дополнительная проверка подразделений
        "Где находится деканат ИГО?",
        "Где находится дирекция ИММиМ?",
        "Где находится дирекция ИСАиИ?",
        "Где находится деканат ФФКиСМ?",
        "Где находится деканат ИЕиС?",
        "Где находится дирекция ИЭиУ?",
        "Где находится дирекция ИЭиАС?",
        "Где находится кафедра БИиИТ?"
    ]

    for question in questions:

        print("\nИсходный запрос:", question)
        print("Обработанный запрос:", normalize_query(question))
