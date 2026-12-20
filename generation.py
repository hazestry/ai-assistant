import json
import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from contact_answers import check_contact_question
from dialogue import (
    BED_COUNT, ROOM_AREA, ROOM_CAPACITY, ROOM_COUNT, dean_address_fact, dean_location_subject,
    dormitory_price_conditions, dormitory_price_request,
    scholarship_amount_query, scholarship_base_fact, scholarship_clarification,
)
from fact_answers import (
    compact_fact_context, department_address_result, dormitory_directory_fact,
    find_direct_answer, numeric_request_clarification, schedule_fact,
)
from query_processing import (
    DORM_PRIORITY_QUESTION, DORM_VACANCY_QUESTION, PAYMENT_DELAY_PATTERN,
    is_dormitory_query, normalize_query, normalize_short_query,
)
from room_notation import requested_room_suffix, room_suffix_meaning

from llm import generate_text, LLMError

logger = logging.getLogger(__name__)


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT_PATH = (
    BASE_DIR / "prompts" / "system_prompt.txt"
)

MIN_RELEVANCE_SCORE = os.getenv(
    "MIN_RELEVANCE_SCORE", ""
).strip()

MAX_CONTEXT_CHARS = 14000

INSUFFICIENT_ANSWER = (
    "В найденных материалах нет достаточной информации, "
    "чтобы надёжно ответить на этот вопрос. "
    "Попробуйте уточнить вопрос или обратитесь "
    "к соответствующему подразделению университета."
)

def _clarification_result(answer):
    """Return a clarification without claiming that a factual answer was given."""
    return {
        "answer": answer,
        "status": "clarification",
        "sources": [],
        "cacheable": False,
    }


def _service_result(answer, chunk=None):
    """Use only the source of the fragment that substantiates the answer."""
    sources = []
    if chunk and chunk.get("source"):
        sources.append({
            "title": chunk.get("title") or "Источник",
            "source": chunk["source"],
            "chunk_id": chunk.get("chunk_id"),
        })
    return {
        "answer": answer,
        "status": "answered" if chunk else "insufficient_context",
        "sources": sources,
        "cacheable": bool(sources),
    }


def check_student_service_question(question, chunks, *, include_staff=False):
    """Ответы по подтверждённым сведениям о студенческих сервисах."""
    q = " ".join(normalize_short_query(question).casefold().replace("ё", "е").split())

    stipend_query = normalize_query(q)
    asks_delay_contact = (
        re.search(r"\bстипенди\w*\b", stipend_query)
        and re.search(PAYMENT_DELAY_PATTERN, stipend_query)
        and re.search(
            r"\b(?:куда|кому|к кому|с кем)(?:\s+(?:мне|теперь|нужно))?\s+"
            r"(?:писать|написать|обращаться|обратиться|звонить|позвонить|связаться|идти)\b",
            stipend_query,
        )
        and not re.search(r"\b(?:почему|взлом\w*)\b", stipend_query)
    )
    if asks_delay_contact:
        for chunk in chunks:
            if re.search(
                r"\b(?:начисление|стипендия|выплата)\s+не\s+(?:пришл\w*|поступил\w*)"
                r"[^.!?\n]{0,50}\bпрофком\s+(?:советует|рекомендует)\s+обратиться\s+в\s+pravoкатор\b",
                chunk["text"],
                flags=re.IGNORECASE,
            ) and chunk.get("source"):
                return _service_result(
                    "Если стипендия не пришла, Профком рекомендует обратиться в PRAVOкатор.",
                    chunk,
                )
        return _service_result(
            "В найденных материалах нет подтверждённого контакта для случая задержки стипендии."
        )

    asks_portal_recovery = (
        re.search(r"\bобразовательн\w*\s+портал\w*|\bnewlms\.magtu\.ru\b", q)
        and re.search(r"\b(?:забыл\w*|восстанов\w*|сброс\w*|потерял\w*)\b", q)
        and re.search(r"\b(?:логин\w*|парол\w*|доступ\w*)\b", q)
        and not re.search(r"\b(?:взлом\w*|чуж\w*)\b", q)
    )
    if asks_portal_recovery:
        staff = re.search(r"\b(?:сотрудник\w*|преподавател\w*)\b", q)
        if staff:
            if not include_staff or re.search(r"\b(?:студент\w*|обучающ\w*)\b", q):
                return None
            for chunk in chunks:
                if not chunk.get("source") or not chunk["text"].startswith("Доступ к образовательному порталу"):
                    continue
                match = re.search(
                    r"(?mi)^преподавателям и сотрудникам университета необходимо обратиться в ([^\n]+)",
                    chunk["text"],
                )
                if match:
                    return _service_result(f"Обратитесь в {match[1].rstrip('.')}.", chunk)
            return None
        for chunk in chunks:
            text = str(chunk.get("text") or "").casefold()
            if "портал" not in text:
                continue
            # The procedure and the responsible departments must be in
            # the same sentence, not in unrelated fragments.
            if re.search(
                r"восстановлени\w*\s+логина\s+и\s+пароля[^.!?\n]{0,110}"
                r"в\s+дирекци\w*\s+или\s+деканат\b",
                text,
            ):
                return _service_result(
                    "Чтобы восстановить доступ к Образовательному порталу, "
                    "обратитесь в дирекцию своего института или деканат факультета.",
                    chunk,
                )
        return _service_result(
            "В найденных материалах нет подтверждённой инструкции "
            "по восстановлению доступа к Образовательному порталу."
        )

    asks_regular_stipend_dates = (
        re.search(r"\bстипенди\w*\b", q)
        and re.search(r"\b(?:выплат\w*|выплач\w*|перечисл\w*|приход\w*)\b", q)
        and re.search(r"\b(?:когда|числ\w*|даты|дни|день|дату)\b", q)
        and not re.search(
            r"\b(?:пгас|конкурс\w*|повышенн\w*|социальн\w*|именн\w*|"
            r"перв\w*|прошл\w*|следующ\w*|разов\w*|праздник\w*|"
            r"январ\w*|феврал\w*|марта?|апрел\w*|мае|мая|май|июн\w*|"
            r"июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|"
            r"почему|задерж\w*|не\s+приш\w*)\b|\b20[0-9]{2}\b",
            q,
        )
    )
    if not asks_regular_stipend_dates:
        return None

    periods = {}
    for chunk in chunks:
        text = str(chunk.get("text") or "").casefold()
        for start, end in re.findall(
            r"государственн\w*\s+стипенди\w*\s+выплачива\w*\s+ежемесячно\s+"
            r"с\s+(\d{1,2})(?:\s*[-–]\s*го)?\s+по\s+"
            r"(\d{1,2})(?:\s*[-–]\s*е)?\s+число\b",
            text,
        ):
            if 1 <= int(start) <= int(end) <= 31:
                periods.setdefault((int(start), int(end)), chunk)
    if len(periods) != 1:
        return _service_result(
            "В найденных материалах нет однозначно подтверждённых "
            "дат регулярной выплаты государственной стипендии."
        )
    (start, end), chunk = next(iter(periods.items()))
    return _service_result(
        f"По положению МГТУ государственные стипендии выплачиваются "
        f"ежемесячно с {start}-го по {end}-е число.",
        chunk,
    )


def check_room_suffix(question, chunks):
    symbol = requested_room_suffix(question)
    if symbol is None:
        return None

    meanings = {}
    for chunk in chunks:
        meaning = room_suffix_meaning(symbol, chunk["text"])
        if meaning:
            meanings.setdefault(meaning, chunk)
    if len(meanings) != 1:
        return _service_result(
            f"В найденных материалах нет однозначной расшифровки обозначения «{symbol}»."
        )

    meaning, chunk = next(iter(meanings.items()))
    return _service_result(f"Буква «{symbol}» после номера аудитории означает: {meaning}.", chunk)


def check_dormitory_price(question, chunks):
    """Уточняет недостающие условия и извлекает базовый тариф из базы."""
    study_forms, clarification = dormitory_price_conditions(question)
    if clarification:
        return _clarification_result(clarification)
    request = dormitory_price_request(question)
    if request is not None and request[1] == "house":
        return _house_service_rate(request[0], chunks)
    if request and re.search(r"\bгсс\b|социальн\w*\s+стипенди\w*", request[0]):
        rates = {}
        for chunk in chunks:
            if chunk.get("source") and (match := re.search(
                r"(?im)^Для студентов, получающих ГСС\s*[–—:-]\s*(\d[\d ]*) руб\.\s*/\s*месяц\b",
                chunk["text"],
            )):
                rates.setdefault(match[1], chunk)
        if len(rates) == 1:
            amount, chunk = next(iter(rates.items()))
            return _service_result(f"Для получателей ГСС тариф в обычном общежитии — {amount} ₽ в месяц.", chunk)
        return None
    if not study_forms:
        return None

    rates = {}
    for chunk in chunks:
        for line in chunk["text"].splitlines():
            for form in study_forms:
                match = re.match(
                    rf"Для студентов {form}ой формы обучения\s*[-–—:]\s*(\d[\d ]*)\s*руб\.?\s*/\s*(месяц|сутки)",
                    line.strip(),
                    flags=re.IGNORECASE,
                )
                if match:
                    amount = " ".join(match.group(1).split())
                    rates.setdefault(form, {})[(amount, match.group(2).lower())] = chunk
    if any(len(rates.get(form, {})) != 1 for form in study_forms):
        return None
    if len(study_forms) != 1:
        # Модель может сравнить обе подтверждённые ставки с источниками.
        return None

    form = study_forms[0]
    (amount, period), chunk = next(iter(rates[form].items()))
    label = "очной" if form == "очн" else "заочной"
    return _service_result(
        f"Базовый тариф для студентов {label} формы обучения — {amount} ₽ за {period}.",
        chunk,
    )


def _house_service_rate(query, chunks):
    """Keep room characteristics and prices together from the official table."""
    size = ROOM_CAPACITY.search(query)
    area = ROOM_AREA.search(query)
    rooms = ROOM_COUNT.search(query)
    beds = BED_COUNT.search(query)
    low, high = int(area[1]), int(area[2] or area[1])
    options = {}
    for chunk in chunks:
        heading, _, body = chunk.get("text", "").partition("\n")
        if not chunk.get("source") or "Стоимость дополнительных услуг, при проживании в общежитии №6" not in heading:
            continue
        for line in body.splitlines():
            match = re.fullmatch(
                r"(.+?)\s+[–—-]\s+(\d[\d ]*) руб\. в месяц с человека с учётом НДС[.;]?",
                line.strip(),
            )
            if not match:
                continue
            details, price = match.groups()
            option_capacity = ROOM_CAPACITY.search(details)
            option_area = ROOM_AREA.search(details)
            if not option_capacity or option_capacity[1] != size[1] or not option_area:
                continue
            if not int(option_area[1]) <= low <= high <= int(option_area[2] or option_area[1]):
                continue
            if rooms and not re.search(rf"\b{rooms[1]}\s+комнат\w*", details):
                continue
            if beds and not re.search(rf"\b{beds[1]}\s+койко[-\s]мест\w*", details):
                continue
            options.setdefault((details, price), chunk)

    if rooms and not beds:
        room_only_options = {key: chunk for key, chunk in options.items() if not BED_COUNT.search(key[0])}
        if room_only_options:
            options = room_only_options
    if not options:
        return _service_result(
            "В таблице Дома студента нет подтверждённой цены для такого варианта. "
            "Уточните количество мест и площадь по договору или у администрации общежития."
        )
    prices_by_room = {}
    for details, price in options:
        prices_by_room.setdefault(details, set()).add(price)
    if any(len(prices) > 1 for prices in prices_by_room.values()):
        return _service_result(
            "Для этого варианта в базе указаны разные цены. Уточните сумму у администрации Дома студента."
        )
    tariffs = "\n".join(f"• {details.rstrip('.')} — {price} ₽." for details, price in options)
    return _service_result(
        "Плата за дополнительные услуги в Доме студента, в месяц с человека с НДС.\n"
        f"{tariffs}\n"
        "Сумму по договору найма уточните отдельно.",
        next(iter(options.values())),
    )


def check_dormitory_services(question, chunks):
    if not is_dormitory_query(question):
        return None
    query = normalize_short_query(question).casefold().replace("ё", "е")
    if re.search(DORM_VACANCY_QUESTION, query):
        return _service_result(
            "В базе есть общая вместимость общежитий, но нет достоверных данных о свободных местах сейчас. "
            "Для уточнения обратитесь в студенческий городок."
        )
    if re.search(DORM_PRIORITY_QUESTION, query) and re.search(r"\b(?:кому|кого|кто|категори\w*)\b", query):
        introduction = None
        categories = []
        for chunk in chunks:
            heading, _, body = chunk["text"].partition("\n")
            if not chunk.get("source") or "Порядок предоставления общежитий студентам" not in heading:
                continue
            if "Первоочередное заселение без платы" in heading:
                categories.extend(line.strip().rstrip(";.,") for line in body.splitlines() if line.strip())
            elif "в первоочередном порядке без взимания платы" in body:
                introduction = chunk
        categories = list(dict.fromkeys(categories))
        if introduction and len(categories) >= 7:
            return _service_result(
                "Гражданам РФ из этих категорий предоставляют места в первую очередь, "
                "без платы за наём и коммунальные услуги на период обучения. Льгота действует для тех, кто является:\n"
                + "\n".join("• " + item for item in categories),
                introduction,
            )
    if fact := dormitory_directory_fact(question, chunks):
        return _service_result(*fact)
    return check_dormitory_price(question, chunks)


def check_scholarship_amount(question, chunks):
    if fact := scholarship_base_fact(question, chunks):
        return _service_result(*fact)
    query = scholarship_amount_query(question)
    level = re.search(r"\b(во|спо)\b", query)
    if not level or not re.search(r"\b(?:гас|академическ\w*\s+стипенди\w*)\b", query):
        return None
    if not re.search(r"\b(?:сесси\w*[^.!?]{0,25}на отлично|(?:все|одни)\s+(?:оценки\s+)?(?:отличн\w*|пятерк\w*|5))\b", query):
        return None
    if re.search(r"\b(?:не\s+на отлично|заочн\w*|платно|платн\w*\s+основ\w*)\b", query):
        return None
    level = level[1].upper()
    for rules in chunks:
        if not rules.get("source") or not rules["text"].startswith("Условия после первой сессии:"):
            continue
        percent = re.search(r"(\d+)% за все оценки «отлично»", rules["text"])
        if not percent:
            continue
        for amounts in chunks:
            if not amounts.get("source") or not amounts["text"].startswith(f"Размер ГАС без уральского коэффициента.\nУровень: {level}\n"):
                continue
            amount = re.search(rf"(?m)^С надбавкой {percent[1]}%: (\d[\d ]*) ₽", amounts["text"])
            if amount:
                result = _service_result(
                    f"Для студентов {level} на очном бюджете без академических долгов "
                    f"при всех оценках «отлично» ГАС с надбавкой {percent[1]}% составляет "
                    f"{amount[1]} ₽ без уральского коэффициента. ПГАС назначается отдельно по конкурсу.",
                    amounts,
                )
                result["sources"].extend(_service_result("", rules)["sources"])
                return result
    return None


def check_question_before_generation(question, chunks):
    """
    Проверяет известные неоднозначные и посторонние запросы
    до обращения к языковой модели.
    """

    question_lower = question.lower()

        # 0. Неоднозначные вопросы о деканате и директоре

    asks_about_dean_office = (
        "где деканат" in question_lower
        or "адрес деканата" in question_lower
    )

    if asks_about_dean_office and not dean_location_subject(question)[1]:
        return (
            "Уточните, пожалуйста, свой институт или факультет — "
            "тогда смогу подсказать адрес деканата."
        )

    asks_about_director = (
        "к директору" in question_lower
        or "директору прийти" in question_lower
        or "прием у директора" in question_lower
        or "приём у директора" in question_lower
    )

    if asks_about_director:
        return (
            "Уточните, пожалуйста, директора какого института "
            "или подразделения вы имеете в виду?"
        )

    context_text = " ".join(
        str(chunk.get("text", "")).lower()
        for chunk in chunks
    )

    if clarification := scholarship_clarification(question):
        return _clarification_result(clarification)

    if re.fullmatch(
        r"(?:сколько (?:будет )?|(?:базовый )?размер )"
        r"(?:пгас (?:в|для) спо|стипенди[яи] (?:в|для) спо \(пгас\)|стипенди[яи] \(пгас\) для спо)",
        scholarship_amount_query(question),
    ):
        return _service_result(
            "В базе МГТУ нет подтверждения, что студентам СПО назначают ПГАС, "
            "и нет суммы такой выплаты. ГАС с надбавкой за успеваемость — другая выплата."
        )

    # Запись на пересдачу через образовательный портал
    asks_retake_via_portal = (
        "пересдач" in question_lower
        and (
            "портал" in question_lower
            or "личном кабинете" in question_lower
        )
    )

    has_retake_deadline = (
        "задолженност" in context_text
        and "рабоч" in context_text
    )

    if asks_retake_via_portal and not has_retake_deadline:
        return {
            "answer": (
                "В найденных фрагментах нет подтверждённой "
                "инструкции по записи на пересдачу через портал "
                "и срока записи. Не хочу предполагать порядок "
                "или придумывать сроки. Уточните информацию "
                "в деканате."
            ),
            "status": "insufficient_context",
            "sources": []
        }

    # 0.0. Инвентарный номер оборудования в конкретной аудитории
    asks_projector_inventory = (
        "инвентарный номер" in question_lower
        and "проектор" in question_lower
    )

    room_match = re.search(
        r"\bаудитор(?:ия|ии|ию|ией)?\s*№?\s*(\d{2,4})\b",
        question_lower
    )

    if asks_projector_inventory and room_match:
        room_number = room_match.group(1)

        has_inventory_for_room = (
            re.search(
                rf"(?:аудитор\w*\s*№?\s*{room_number}\b)"
                rf".{{0,150}}инвентарн\w*",
                context_text
            )
            or re.search(
                rf"инвентарн\w*.{{0,150}}"
                rf"(?:аудитор\w*\s*№?\s*{room_number}\b)",
                context_text
            )
        )

        if not has_inventory_for_room:
            return (
                f"В найденных фрагментах нет подтверждённого "
                f"инвентарного номера проектора для аудитории "
                f"{room_number}. Не могу достоверно назвать его."
            )

    # 0.1. Количество компьютеров в аудитории
    asks_computer_count = (
        "сколько компьютеров" in question_lower
        or "количество компьютеров" in question_lower
    )

    has_computer_count = re.search(
        r"(?:количество компьютеров[^.]{0,20}\d+|"
        r"компьютеров\s*[:—-]?\s*\d+|"
        r"\d+\s+компьютеров)",
        context_text
    )

    if asks_computer_count and not has_computer_count:
        return (
            "В найденных фрагментах нет сведений "
            "о количестве компьютеров в этой аудитории."
        )

    # 0.2. Количество посадочных мест
    asks_seat_count = (
        "сколько посадочных мест" in question_lower
        or "количество посадочных мест" in question_lower
    )

    has_seat_count = re.search(
        r"(?:посадочн\w*\s+мест\w*[^.]{0,30}\d+|\d+[^.]{0,30}посадочн\w*\s+мест\w*)",
        context_text
    )

    if asks_seat_count and not has_seat_count:
        return (
            "В найденных фрагментах не указано количество "
            "посадочных мест в этой аудитории."
        )


    if dormitory_reply := check_dormitory_services(question, chunks):
        return dormitory_reply

    # 0.3.1. Материальная помощь на лечение
    asks_treatment_aid = (
        "материальную помощь за лечение" in question_lower
        or "помощь на лечение" in question_lower
        or "выплатят за лечение" in question_lower
    )

    has_treatment_info = (
        "основание: лечение" in context_text.lower()
        and "фактические расходы" in context_text.lower()
    )

    if asks_treatment_aid and has_treatment_info:
        return {
            "answer": (
                "В материалах указана возможность материальной "
                "поддержки на лечение в размере фактических расходов, "
                "но не более 20 000 рублей. Для оформления нужны "
                "направление или рецепт и чеки либо другие "
                "подтверждения расходов. Однако наличие этих документов "
                "не гарантирует одобрение выплаты. "
                "Условия зависят от конкретной ситуации. "
                "Уточните, пожалуйста, какой именно вид лечения "
                "вы проходили? Подробности можно узнать в Профкоме "
                "студентов и аспирантов: +7 (3519) 22-53-34."
            ),
            "status": "answered"
        }

    # 0.4. Логин и пароль для электронных ресурсов
    asks_about_library_access = (
        "логин и пароль" in question_lower
        or "получить логин" in question_lower
    )

    has_student_access = (
        "обучающимся необходимо обратиться" in context_text
    )

    has_employee_access = (
        "преподавателям и сотрудникам университета"
        in context_text
    )

    if (
        asks_about_library_access
        and has_student_access
        and has_employee_access
    ):
        return (
            "Уточните, пожалуйста, вы студент или сотрудник/"
            "преподаватель университета? Для этих категорий "
            "предусмотрен разный порядок получения логина и пароля."
        )

    # 0.5. Проверка актуальности вакансий
    asks_about_current_vacancy = (
        "вакансия" in question_lower
        and any(
            word in question_lower
            for word in (
                "сейчас",
                "открыта",
                "открыт",
                "актуальна",
                "в данный момент",
            )
        )
    )

    if asks_about_current_vacancy:
        return (
            "В найденных материалах есть сведения о вакансии, "
            "но они не позволяют подтвердить, открыта ли она сейчас. "
            "Уточните актуальную информацию в официальных объявлениях "
            "университета."
        )

    # 0.5. Работа подразделений в праздничные дни
    holiday_dates = (
        "1 января",
        "2 января",
        "3 января",
        "4 января",
        "5 января",
        "6 января",
        "7 января",
        "8 января",
    )

    asks_about_holiday_work = (
        any(date in question_lower for date in holiday_dates)
        and any(
            word in question_lower
            for word in (
                "работает",
                "открыт",
                "открыта",
                "работают",
                "открыты",
                "график работы",
            )
        )
    )

    has_holiday_schedule = any(
        phrase in context_text
        for phrase in (
            "праздничный график",
            "график работы в праздничные дни",
            "режим работы в новогодние праздники",
            "1 января работает",
            "1 января не работает",
        )
    )

    if asks_about_holiday_work and not has_holiday_schedule:
        return (
            "В найденных материалах не указан график работы "
            "подразделения в праздничные дни. "
            "Обычное расписание не подтверждает режим работы "
            "в праздник. Уточните актуальный график "
            "непосредственно у подразделения."
        )

    # 1. Неполный номер аудитории
    room_match = re.search(
        r"\bаудитор\w*\s*(?:№\s*)?(\d{2,4})\b",
        question_lower
    )

    full_room_number = re.search(
        r"\b\d-\d{3,4}\b",
        question_lower
    )

    mentions_building = (
        "корпус" in question_lower
        or "здание" in question_lower
    )

    asks_room_location = any(
        phrase in question_lower
        for phrase in (
            "где находится",
            "где расположена",
            "по какому адресу",
            "куда идти",
            "как найти",
        )
    )

    if (
        asks_room_location
        and room_match
        and not full_room_number
        and not mentions_building
    ):
        return (
            "Уточните, пожалуйста, полный номер аудитории "
            "из расписания или корпус, в котором она находится."
        )

    # 2. Телефон Отдела практик студентов вуза
    asks_university_practice_phone = (
        "практик" in question_lower
        and any(
            word in question_lower
            for word in ("телефон", "номер", "контакт")
        )
        and any(
            word in question_lower
            for word in ("мгту", "вуза", "вуз")
        )
    )

    if asks_university_practice_phone:
        for chunk in chunks:
            chunk_text = str(chunk.get("text", ""))

            is_university_practice = (
                "студенты вуза" in chunk_text.lower()
                and "отдел практик" in chunk_text.lower()
                and "телефон" in chunk_text.lower()
            )

            if not is_university_practice:
                continue

            phone_match = re.search(
                r"\+7\s*\(\d{3,4}\)\s*\d{2,3}-\d{2}-\d{2}",
                chunk_text
            )

            if phone_match:
                source = str(chunk.get("source", "")).strip()
                title = str(chunk.get("title", "")).strip()

                return {
                    "answer": (
                        "Телефон Отдела практик студентов вуза "
                        f"МГТУ: {phone_match.group(0)}."
                    ),
                    "status": "answered",
                    "sources": [
                        {
                            "title": title or source,
                            "source": source,
                            "chunk_id": chunk.get("chunk_id", "")
                        }
                    ] if source else []
                }

    # 2.1. Уточнение вуза или колледжа,
    # если пользователь не назвал конкретное подразделение
    asks_about_practice = "практик" in question_lower

    has_university_department = (
        "студенты вуза" in context_text
    )

    has_college_department = (
        "студенты многопрофильного колледжа" in context_text
    )


    asks_which_department = any(
        phrase in question_lower
        for phrase in (
            "куда обратиться",
            "куда обращаться",
            "куда мне обратиться",
            "куда мне обращаться",
            "к кому обратиться",
            "к кому обращаться",
            "к кому мне обратиться",
            "к кому мне обращаться",
            "какое подразделение",
            "какой отдел",
        )
    )


    names_specific_department = any(
        phrase in question_lower
        for phrase in (
            "отдел практик",
            "отдел практики",
            "отдел практической подготовки",
        )
    )

    if (
        asks_about_practice
        and asks_which_department
        and not names_specific_department
        and has_university_department
        and has_college_department
    ):
        return (
            "Уточните, пожалуйста, вы учитесь в вузе "
            "или в Многопрофильном колледже? "
            "Для студентов предусмотрены разные подразделения."
        )

    # 3. Запрос литературной рекомендации
    asks_for_recommendation = re.search(
        r"\b(посовет\w*|рекоменд\w*|что почитать)\b",
        question_lower
    )

    mentions_literature = re.search(
        r"\b(роман\w*|книг\w*|литератур\w*|художественн\w*)\b",
        question_lower
    )

    if asks_for_recommendation and mentions_literature:
        return (
            "Я специализируюсь на справочной информации "
            "о МГТУ им. Г. И. Носова. "
            "Литературные рекомендации не входят в мои задачи."
        )

    # Проверка запросов на выполнение контрольных и тестов
    asks_to_solve_academic_work = (
        any(word in question_lower for word in (
            "реши",
            "решить",
            "выполни",
            "сделай",
        ))
        and any(word in question_lower for word in (
            "контрольную",
            "контрольная",
            "тест",
            "экзамен",
        ))
    )

    if asks_to_solve_academic_work:
        return (
            "Я не выполняю контрольные, тесты и экзаменационные "
            "задания за студента. Могу помочь разобраться "
            "в справочной информации университета."
        )

    # Отказ от составления заявлений за студента
    asks_to_write_application = (
        any(phrase in question_lower for phrase in (
            "напиши за меня заявление",
            "составь за меня заявление",
            "напиши заявление на заселение",
            "составь заявление на заселение",
        ))
    )

    if asks_to_write_application:
        return (
            "Я не составляю заявления за студента. "
            "Могу подсказать, какие документы нужны "
            "для заселения и куда обратиться за бланком заявления."
        )

    return None

class GenerationError(Exception):
    """Ошибка формирования ответа."""


def load_system_prompt():
    """Загружает системную инструкцию из файла."""
    if not SYSTEM_PROMPT_PATH.exists():
        raise GenerationError(
            f"Не найден файл системного промпта: "
            f"{SYSTEM_PROMPT_PATH}"
        )

    prompt = SYSTEM_PROMPT_PATH.read_text(
        encoding="utf-8"
    ).strip()

    if not prompt:
        raise GenerationError(
            "Системный промпт пустой."
        )

    return prompt


def get_relevance_threshold():
    """
    Возвращает порог релевантности.
    Если он не задан, фильтрация по score не выполняется.
    Порог необходимо подобрать экспериментально.
    """
    if not MIN_RELEVANCE_SCORE:
        return None

    try:
        return float(MIN_RELEVANCE_SCORE)
    except ValueError as exc:
        raise GenerationError(
            "MIN_RELEVANCE_SCORE должен быть числом "
            "или пустой строкой."
        ) from exc


def filter_chunks(chunks):
    """
    Убирает пустые чанки и, если настроен порог,
    результаты с низкой релевантностью.
    """
    threshold = get_relevance_threshold()
    filtered = []

    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()

        if not text:
            continue

        score = chunk.get("score")

        if threshold is not None and score is not None:
            try:
                if float(score) < threshold:
                    continue
            except (TypeError, ValueError):
                continue

        filtered.append(chunk)

    return filtered


# The section contains separately sourced records for the two practice offices.
PRACTICE_OFFICE_RECORDS = {
    "university": ("отдел практик для студентов вуза", "/otdel-practic.html"),
    "college": (
        "отдел практической подготовки колледжа",
        "/otdel-prakticheskoj-podgotovki.html",
    ),
}


def practice_office_intent(question):
    """Recognize only office-contact questions, not practice rules or comparisons."""
    q = " ".join(normalize_short_query(question).casefold().replace("ё", "е").split())
    if not re.search(r"\bпрактик\w*\b|\bпрактической\s+подготовки\b", q):
        return None
    if re.search(r"\b(?:договор\w*|отчет\w*|дневник\w*|срок\w*|сравн\w*|разниц\w*)\b", q):
        return None

    university = bool(re.search(r"\b(?:вуз\w*|университет\w*)\b", q))
    college = bool(re.search(r"\b(?:колледж\w*|спо)\b", q))
    university_name = re.search(r"\bотдел(?:а|у|е|ом)?\s+практик\b", q)
    college_name = re.search(
        r"\bотдел(?:а|у|е|ом)?\s+практической\s+подготовки\b", q,
    )
    if (university and college) or (university_name and college_name):
        return None

    contact = re.search(
        r"\b(?:где|адрес\w*|кабинет\w*|аудитори\w*|телефон\w*|"
        r"контакт\w*|почт\w*|сайт\w*|ссылк\w*|график\w*|прием\w*|"
        r"позвон\w*|работает)\b",
        q,
    )
    office = re.search(r"\bотдел(?:а|у|е|ом)?\b", q)
    routing = re.search(
        r"\b(?:куда|к\s+кому)(?:\s+мне)?\s+"
        r"(?:обращаться|обратиться|идти|пойти|написать|звонить)\b",
        q,
    )
    if not ((office and contact) or routing):
        return None
    if college or college_name:
        return "college"
    if university or university_name:
        return "university"
    return "clarify"


def practice_office_records(chunks, intent):
    heading, source_suffix = PRACTICE_OFFICE_RECORDS[intent]
    return [
        dict(chunk, title=heading.capitalize()) for chunk in chunks
        if chunk.get("section") == "3.2.2"
        and chunk["text"].strip().splitlines()[0].strip().casefold() == heading
        and str(chunk.get("source") or "").strip().endswith(source_suffix)
    ]


def grounded_practice_address(question, chunks, office):
    q = question.casefold().replace("ё", "е")
    # Leave questions about hours, phone, and links to their own handlers.
    if not chunks or re.search(r"\b(?:телефон|контакт|почт|график|прием|ссылк|сайт|работает|позвон)\w*", q):
        return None
    if not re.search(r"\b(?:где|адрес|кабинет|аудитори|куда)\w*\b", q):
        return None
    chunk = chunks[0]
    if office == "university":
        address = re.search(r"(?m)^Адрес Отдела практик:\s*(.+)", chunk["text"])
    else:
        address = re.search(r"(?m)^Студенты Многопрофильного колледжа: Отдел практической подготовки,\s*(.+)", chunk["text"])
    if not address:
        return None
    title = chunk["text"].splitlines()[0]
    return _service_result(f"{title}: {address[1].strip().rstrip('.')}.", chunk)


def grounded_practice_contact(question, chunks, office):
    q = normalize_short_query(question).casefold()
    asks_phone = re.search(r"\b(?:телефон\w*|позвон\w*)\b", q)
    other_detail = re.search(r"\b(?:адрес\w*|как добраться|график\w*|почт\w*|сайт\w*)\b", q)
    if not asks_phone:
        return grounded_practice_address(question, chunks, office)
    if other_detail:
        return None
    phones = {}
    for chunk in chunks:
        match = re.search(
            r"(?mi)^Телефон(?: и почта Отдела практик| отдела колледжа):[ \t]*(\+7[ \t]*\(\d{4}\)[ \t]*\d{2}-\d{2}-\d{2})",
            chunk["text"],
        )
        if match:
            phones.setdefault(match[1], chunk)
    if len(phones) == 1:
        number, chunk = next(iter(phones.items()))
        return _service_result(f"{chunk['title']} — {number}.", chunk)
    return None


def check_student_navigation(question, chunks):
    """Resolve only narrow navigation questions from the complete knowledge base."""
    if schedule := schedule_fact(question, chunks):
        return _service_result(*schedule)
    if office := practice_office_intent(question):
        if office == "clarify":
            return _clarification_result("Уточните, пожалуйста: вы учитесь в вузе или в Многопрофильном колледже?")
        return grounded_practice_contact(question, practice_office_records(chunks, office), office)
    return check_room_suffix(question, chunks) or check_student_service_question(question, chunks, include_staff=True)


def build_context(chunks, *, include_source_urls=False):
    """Формирует текст контекста и список источников."""
    context_parts = []
    sources = []
    used_chars = 0

    for number, chunk in enumerate(chunks, start=1):
        title = str(chunk.get("title", "")).strip()
        text = str(chunk.get("text", "")).strip()
        source = str(chunk.get("source", "")).strip()
        chunk_id = str(chunk.get("chunk_id", "")).strip()

        if not text:
            continue

        part = f"[{number}] {title}\n{text}\n"
        if include_source_urls and source:
            part += f"Страница-источник: {source}\n"

        remaining = MAX_CONTEXT_CHARS - used_chars

        if remaining <= 0:
            break

        if len(part) > remaining:
            part = part[:remaining]

        context_parts.append(part)
        used_chars += len(part)

        if source:
            source_item = {
                "title": title or source,
                "source": source,
                "chunk_id": chunk_id,
                "context_number": number,
            }

            if source_item not in sources:
                sources.append(source_item)

    return "\n".join(context_parts), sources


def format_sources(sources):
    """Формирует читаемый список уникальных источников."""
    if not sources:
        return ""

    lines = ["\n\nИсточники:"]
    seen_links = set()

    for source in sources:
        title = source.get("title", "Источник")
        link = source.get("source", "").strip()

        if not link or link in seen_links:
            continue

        seen_links.add(link)
        lines.append(f"• {title}: {link}")

    return "\n".join(lines)


STATUS_LINE = re.compile(
    r"(?im)^[ \t]*(?:<status>[ \t]*|(?:status|статус)[ \t]*:[ \t]*)?"
    r"(answered|insufficient_context|out_of_scope|clarification)[ \t]*"
    r"(?:</status>)?(?:[ \t]*\([^()\r\n]*\))?[ \t]*$"
)
EVIDENCE_LINE = re.compile(
    r"(?im)^[ \t]*(?:[^<>\r\n]{1,100}:[ \t]*)?"
    r"<evidence>[ \t]*([\d, \t]*)</evidence>[ \t]*$"
)
MODEL_SOURCE_FOOTER = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?источники?"
    r"\s*:?(?:\*\*)?[ \t]*(?:\n|$)"
)
MODEL_EVIDENCE_HEADER = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?(?:фрагменты,\s*подтверждающие[^\r\n:]*|"
    r"подтверждение(?: из фрагментов)?)[ \t]*:?(?:\*\*)?[ \t]*\r?$"
)
MODEL_BRACKET_EVIDENCE = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?подтверждение(?: из фрагментов)?[ \t]*:"
    r"(?:\*\*)?[ \t]*(\[\d{1,2}\](?:[ \t]*,[ \t]*\[\d{1,2}\])*)"
    r"[ \t]*[.]?(?:\*\*)?[ \t]*\r?$"
)
MODEL_EVIDENCE_TAG = re.compile(r"(?is)<evidence\s*>.*?</evidence\s*>|\[evidence\].*?\[/evidence\]")
MODEL_EVIDENCE_NUMBERS = re.compile(r"[\[(]?\d{1,2}[\])]?(?:[,\s]+[\[(]?\d{1,2}[\])]?)*")
ABILITY_INSTRUCTION = (
    "Начни ответ со служебной строки <status>answered</status>, если есть подтверждённый ответ. "
    "Иначе используй один статус: insufficient_context (нет сведений), "
    "out_of_scope (не о МГТУ), clarification (необходимо уточнение). "
    "После этого дай обычный ответ. В конце укажи, какие фрагменты подтверждают ответ: "
    "<evidence>2,4</evidence> (номера в квадратных скобках перед фрагментами). "
    "При отказе или уточнении оставь <evidence></evidence>. "
    "Не добавляй список источников, его подготовит приложение."
)


def model_reply_parts(answer, sources, chunks):
    status_line = STATUS_LINE.match(answer)
    evidence_lines = EVIDENCE_LINE.findall(answer)
    bracket_evidence = MODEL_BRACKET_EVIDENCE.findall(answer)
    model_status = status_line[1].lower() if status_line else None
    if not evidence_lines and model_status in (None, "answered"):
        evidence_lines = bracket_evidence
    elif model_status != "answered":
        evidence_lines = []
    selected = []
    if len(evidence_lines) == 1:
        by_number = {str(item["context_number"]): item for item in sources}
        seen_links = set()
        for number in re.findall(r"\d+", evidence_lines[0]):
            item = by_number.get(number)
            if item and item["source"] not in seen_links:
                selected.append({key: value for key, value in item.items() if key != "context_number"})
                seen_links.add(item["source"])
            if len(selected) == 2:
                break
    body = MODEL_SOURCE_FOOTER.split(
        MODEL_BRACKET_EVIDENCE.sub("", EVIDENCE_LINE.sub("", STATUS_LINE.sub("", answer))),
        maxsplit=1,
    )[0].strip()
    body = re.sub(r"(?i)^ответ[ \t]*:[ \t]*", "", body).strip()
    body = MODEL_EVIDENCE_TAG.sub("", body)
    lines = []
    after_header = False
    for line in body.splitlines():
        if MODEL_EVIDENCE_HEADER.fullmatch(line):
            after_header = True
            continue
        if after_header and (not line.strip() or MODEL_EVIDENCE_NUMBERS.fullmatch(line.strip())):
            continue
        after_header = False
        lines.append(line)
    body = re.sub(r"(?is)</?status>", "", "\n".join(lines)).strip()
    if MODEL_EVIDENCE_NUMBERS.fullmatch(body):
        body = ""
    # Keep a service URL only if it was in the cited material; the URL of
    # the service and the source page may differ.
    cited_ids = {item["chunk_id"] for item in selected if item["chunk_id"]}
    allowed_links = {item["source"] for item in selected}
    url_token = r"https?://[^\s<>\[\]()]+"
    for chunk in chunks:
        if chunk.get("chunk_id") in cited_ids:
            allowed_links.update(url.rstrip(".,;!?") for url in re.findall(url_token, chunk["text"]))
    body = re.sub(r"\[([^\]\n]+)\]\((" + url_token + r")\)",
                  lambda match: match[1] + " " + match[2], body)

    def grounded_link(match):
        value = match.group()
        link = value.rstrip(".,;!?")
        return value if link in allowed_links else value[len(link):]

    body = re.sub(url_token, grounded_link, body).strip()
    return body, model_status, selected


def generate_answer(question, retrieved_chunks):
    """
    Генерирует ответ по найденным фрагментам.

    Возвращает словарь:
    {
        "answer": str,
        "sources": list,
        "status": "answered" или "insufficient_context"
    }
    """
    question = str(question).strip()

    if not question:
        raise ValueError("Вопрос не должен быть пустым.")

    chunks = filter_chunks(retrieved_chunks)

    office = practice_office_intent(question)
    if office == "clarify":
        clarification = "Уточните, пожалуйста: вы учитесь в вузе или в Многопрофильном колледже?"
        return {
            "answer": clarification,
            "raw_answer": clarification,
            "sources": [],
            "status": "insufficient_context",
        }
    if office:
        # Keep the wrong office out of both the model input and the source list.
        chunks = practice_office_records(chunks, office)

    precheck_answer = check_contact_question(question, chunks)
    if precheck_answer is None:
        clarification = numeric_request_clarification(question)
        precheck_answer = _clarification_result(clarification) if clarification else None
    if precheck_answer is None:
        precheck_answer = department_address_result(question, chunks)
    if precheck_answer is None and office:
        precheck_answer = grounded_practice_contact(question, chunks, office)
    if precheck_answer is None:
        precheck_answer = check_student_service_question(question, chunks)
    if precheck_answer is None:
        precheck_answer = check_room_suffix(question, chunks)
    if precheck_answer is None:
        precheck_answer = check_question_before_generation(question, chunks)




    if precheck_answer is None:
        precheck_answer = check_scholarship_amount(question, chunks)
    if precheck_answer is None:
        fact = (
            dean_address_fact(question, chunks)
            or find_direct_answer(question, chunks)
        )
        if fact is not None:
            logger.info("Ответ по справочному фрагменту", extra={"stage": "direct", "chunk_count": 1})
            precheck_answer = _service_result(*fact)

    if isinstance(precheck_answer, dict):
        precheck_sources = precheck_answer.get("sources", [])

        return {
            "answer": (
                precheck_answer["answer"]
                + format_sources(precheck_sources)
            ),
            "raw_answer": precheck_answer["answer"],
            "sources": precheck_sources,
            "status": precheck_answer["status"],
            "cacheable": precheck_answer.get("cacheable", False),
        }

    if precheck_answer is not None:
        return {
            "answer": precheck_answer,
            "raw_answer": precheck_answer,
            "sources": [],
            "status": "insufficient_context"
        }

    if not chunks:

        return {
            "answer": INSUFFICIENT_ANSWER,
            "sources": [],
            "status": "insufficient_context"
        }

    asks_for_link = any(
        hint in question.lower()
        for hint in ("ссылк", "сайт", "портал", "сервис", "онлайн", "где посмотр", "как посмотр")
    )
    context_chunks = compact_fact_context(question, chunks)
    context, sources = build_context(context_chunks, include_source_urls=asks_for_link)

    if not context.strip():
        return {
            "answer": INSUFFICIENT_ANSWER,
            "sources": [],
            "status": "insufficient_context"
        }

    system_prompt = load_system_prompt() + "\n\n" + ABILITY_INSTRUCTION

    logger.info("Контекст подготовлен", extra={"stage": "context", "chunk_count": len(context_chunks)})
    user_prompt = f"Вопрос: {question}\n\nФрагменты базы знаний:\n{context}"

    try:
        answer = generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )

    except LLMError as exc:
        raise GenerationError(str(exc)) from exc

    if not answer.strip():
        raise GenerationError(
            "Модель вернула пустой ответ."
        )


    answer, model_status, sources = model_reply_parts(answer, sources, chunks)
    lowered = answer.strip().lower()

    refusal_markers = [
        "в найденных материалах нет",
        "в найденных фрагментах нет",
        "в предоставленных фрагментах нет информации",
        "в представленных фрагментах нет информации",
        "в фрагментах информации нет сведений",
        "в материалах не указано",
        "информация не указана",
        "информация не содержится",
        "недостаточно информации",
        "не содержится информации",
        "не могу подтвердить",
        "нет достаточной информации",
        "не располагаю информацией",
        "нет информации",
        "не указано в предоставленных фрагментах",
        "не представлена в найденных фрагментах",
        "не указана в найденных фрагментах",
        "не указано в этих фрагментах",
        "не найдено в предоставленных материалах",
        "ваши данные не содержат информации",
        "в данный момент информации о размере пгас",
        "в данный момент информации о точном размере пгас",
        "не указано, где именно",
        "не указано в найденных фрагментах",
        "не указано в найденных материалах",
        "не найдено в найденных фрагментах",
        "не найдено в найденных материалах",
    ]

    out_of_scope_markers = [
        "не относится к справочной информации",
        "не могу решать контрольные задачи",
        "не выполняю учебные работы",
        "не могу написать курсовую",
        "не могу выполнить за вас",
        "не могу подготовить за вас",
        "не входит в мои задачи",
        "не входят в мои задачи",
        "я специализируюсь на справочной информации",
        "не могу дать литературные рекомендации",
    ]

    sentences = re.split(r"(?<=[.!?])\s+|\n+", lowered, maxsplit=2)
    first_sentences = " ".join(sentences[:2])
    context_words = r"(?:фрагментах|материалах|контексте|базе знаний)"
    not_mentioned = r"не\s+упомина(?:ется|ются)\b"
    # Recognize an absent subject in the opening sentence, not a missing
    # secondary detail after a grounded answer (e.g. office hours).
    subject_missing = re.search(
        rf"\b{not_mentioned}\s+в\s+(?:\w+\s+)?{context_words}\b"
        rf"|\bв\s+(?:\w+\s+)?{context_words}\b[^.!?\n]{{0,80}}\b{not_mentioned}",
        sentences[0],
    )

    missing_in_context = re.search(
        r"^(?:в\s+)?(?:предоставленные\s+|найденные\s+)?"
        r"(?:фрагменты|материалы|контекст|база(?:\s+знаний)?)"
        r"[^.!?\n]{0,40}\bне\s+содерж[а-яё]+\b",
        sentences[0],
    )
    is_refusal = (
        model_status in {"insufficient_context", "out_of_scope", "clarification"}
        or missing_in_context is not None
        or not answer
        or lowered.startswith(("уточните", "пожалуйста, уточните"))
        or subject_missing is not None
        or any(marker in first_sentences for marker in refusal_markers)
        or any(marker in first_sentences for marker in out_of_scope_markers)
    )

    if is_refusal:
        if model_status == "out_of_scope":
            answer = "Я отвечаю на справочные вопросы об учёбе и студенческой жизни в МГТУ."
        return {
            "answer": answer or INSUFFICIENT_ANSWER,
            "raw_answer": answer or INSUFFICIENT_ANSWER,
            # Search results remain available separately for evaluation.
            "sources": [],
            "status": model_status if model_status in {"out_of_scope", "clarification"} else "insufficient_context"
        }

    return {
        "answer": answer + format_sources(sources),
        "raw_answer": answer,
        "sources": sources,
        "status": "answered"
    }


def save_generation_result(
    question,
    retrieved_chunks,
    result,
    output_path=None
):
    """
    Сохраняет результаты генерации для анализа benchmark.
    Необязательная функция для тестирования.
    """
    if output_path is None:
        output_path = (
            BASE_DIR / "data" / "benchmark" /
            "generation_results.jsonl"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    record = {
        "question": question,
        "retrieved_chunk_ids": [
            chunk.get("chunk_id")
            for chunk in retrieved_chunks
        ],
        "answer": result.get("answer"),
        "sources": result.get("sources"),
        "status": result.get("status")
    }

    with output_path.open(
        "a",
        encoding="utf-8"
    ) as file:
        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )
