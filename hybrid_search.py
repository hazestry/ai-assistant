import re

from retrieval import initialize_retrieval, search
from lexical_search import create_lexical_index, lexical_search
from embeddings import create_embeddings
from query_processing import PAYMENT_DELAY_PATTERN, normalize_query
from room_notation import requested_room_suffix, room_suffix_meaning
from fact_answers import DIRECTORY_ENTITIES
from dialogue import dormitory_price_request


# Константа метода объединения результатов RRF
RRF_K = 60

# Стандартное количество кандидатов
CANDIDATES = 20

# Расширенное количество кандидатов для запросов
# о руководстве учебных подразделений
ADMIN_CANDIDATES = 50

# Расширенная выдача для отдельных справочных запросов:
# релевантные документы могут не попасть в первые 20 кандидатов.
SPECIAL_CANDIDATES = 50

# Признаки административных подразделений
ADMIN_PATTERN = r"\b(?:дирекци\w*|деканат\w*|директор\w*|декан\w*)\b"

# Признаки запроса о местоположении
LOCATION_PATTERN = (
    r"\b(?:где|адрес\w*|кабинет\w*|аудитори\w*|наход\w*)\b"
)


# Определяем, относится ли запрос к руководству подразделения
def is_admin_query(query):

    query = query.lower()

    # Проверяем наличие административных терминов
    has_admin = bool(re.search(ADMIN_PATTERN, query))

    # Не применяем правило к запросам о кафедрах
    has_department = bool(re.search(r"\bкафедр\w*\b", query))

    return has_admin and not has_department


# Извлекаем сокращения институтов и факультетов
def extract_entity_names(query):

    # Нормализуем запрос, чтобы раскрыть сокращения
    normalized_query = normalize_query(query)

    # Извлекаем полные названия и сокращения
    # из словаря университетских аббревиатур
    from query_processing import ABBREVIATIONS

    entities = []

    for abbreviation, replacement in ABBREVIATIONS.items():

        # Проверяем только институты и факультеты
        full_name = replacement.split("(")[0].strip().lower()

        if not full_name.startswith(("институт", "факультет")):
            continue

        # Проверяем наличие сокращения или полного названия
        if (
            re.search(
                rf"\b{re.escape(abbreviation)}\b",
                normalized_query.lower()
            )
            or full_name in normalized_query.lower()
        ):
            entities.append((abbreviation.lower(), full_name))

    # Отдельно учитываем многопрофильный колледж
    if re.search(r"\bколледж\w*\b", normalized_query.lower()):
        entities.append(("колледж", "многопрофильный колледж"))

    return entities


# Проверяем соответствие чанка указанному подразделению
def matches_entity(chunk, entities):

    text = chunk["text"].lower()

    for abbreviation, full_name in entities:

        # Проверяем сокращение и полное название
        if (
            re.search(
                rf"\b{re.escape(abbreviation)}\b",
                text
            )
            or full_name in text
        ):
            return True

    return False


# Название отдельного общежития во всех основных падежах
STUDENT_HOUSE_PATTERN = r'\bдом(?:а|е|у|ом)?\s+студент(?:а|ов)\b'


PRACTICE_OFFICE_PATTERNS = {
    "university_practice_office": r"\bотдел(?:а|у|е|ом)?\s+практики?\b",
    "college_practice_office": r"\bотдел(?:а|у|е|ом)?\s+практической\s+подготовки\b",
}
PRACTICE_OFFICE_DETAILS = (
    r"\b(?:адрес\w*|телефон\w*|почт\w*|каб(?:инет\w*)?|ауд(?:итори\w*)?|ул)\b"
)


DIRECTOR_TITLE = r"\bдиректор(?:а|у|е|ом)?\b"
DIRECTOR_CARD = r"(?m)^[ \t]*(?:директор\s*:|директор\s+(?:студгород\w*|студенческ\w*\s+городка)\s*$)"
DIRECTORY_CONTACT = r"\b(?:телефон|адрес|ауд|каб|график|режим)\b|(?:e-mail|@|\+7\s*\()"
DIRECTORY_HOURS = r"\b(?:график|режим)\s+(?:работы|приема)\b|\b\d{1,2}[:.]\d{2}\s*[-–]\s*\d{1,2}[:.]\d{2}"
DORM_NUMBER = re.compile(r"\b(?:общежити|общаг)\w*\s*(?:№\s*|номер\s+)?(\d+)\b")
DORM_CAPACITY = r"\b(?:сколько|количество|число)\s+(?:всего\s+)?мест\b"
GAS_LEVEL = r"\b(во|спо)\b"


# Определяем отдельные типы запросов, требующие уточнения выдачи
def detect_special_intent(query):

    if requested_room_suffix(query):
        return "room_suffix"

    text = normalize_query(query).lower().replace("ё", "е")

    practice_offices = [
        intent for intent, pattern in PRACTICE_OFFICE_PATTERNS.items()
        if re.search(pattern, text)
    ]
    if len(practice_offices) == 1:
        return practice_offices[0]

    if re.search(DIRECTOR_TITLE, text) and not re.search(r"\b(?:заместител\w*|замдиректор\w*)\b", text):
        directory_matches = [
            intent for intent, pattern in DIRECTORY_ENTITIES.items()
            if re.search(pattern, text)
        ]
        if len(directory_matches) == 1:
            return directory_matches[0]

    # Вопрос о задержке стипендии, а не об условиях назначения.
    if "стипенди" in text and re.search(PAYMENT_DELAY_PATTERN, text):
        return "scholarship_delay"

    # Вопрос о просмотре обычного расписания занятий.
    # Не смешиваем его с экзаменами, звонками, ошибками и графиком года.
    schedule_query = (
        "расписани" in text
        and bool(re.search(
            r"\b(?:где|посмотр\w*|найти|найду|узна\w*|откр\w*|"
            r"покаж\w*|провер\w*)\b", text
        ))
        and not bool(re.search(
            r"\b(?:экзамен\w*|зачет\w*|сесси\w*|гиа|звонк\w*|"
            r"пересдач\w*|календар\w*|каникул\w*|практик\w*|"
            r"ошиб\w*|парол\w*|шифр\w*)\b", text
        ))
    )

    if schedule_query:
        return "class_schedule"

    if DORM_NUMBER.search(text) and not re.search(r"\b(?:телефон\w*|позвон\w*|паспортист\w*)\b", text):
        if re.search(r"\bкомендант\w*\b", text):
            return "dorm_commandant"
        if re.search(DORM_CAPACITY, text) and not re.search(r"\b(?:свободн\w*|остал\w*)\b", text):
            return "dorm_capacity"

    if "общежити" in text and re.search(r"\b(?:первоочеред\w*|внеочеред\w*)\b", text):
        return "priority_dormitory"

    dorm_price = dormitory_price_request(query)
    if dorm_price:
        _, dorm_kind = dorm_price
        if dorm_kind == "ordinary" or (dorm_kind is None and re.search(r"\b(?:гсс|абитуриент\w*)\b", text)):
            return "ordinary_dormitory"
        if dorm_kind is None and not re.search(r"\bльгот\w*\b", text):
            return "dormitory_tariffs"

    if (
        re.search(GAS_LEVEL, text)
        and re.search(r"\bакадемическ\w*\s+стипенди\w*\b", text)
        and re.search(r"\b(?:сесси\w*|отличн\w*|надбавк\w*|оценк\w*|пятерк\w*)\b", text)
        and not re.search(r"\b(?:социальн\w*|гсс|задерж\w*|перечисл\w*|дат\w*)\b", text)
    ):
        return "academic_stipend_award"

    # Пользователь спрашивает о стоимости проживания и явно
    # исключает «Дом студента» из подходящих вариантов.
    excludes_student_house = bool(re.search(
        r'\b(?:не\s+(?:в\s+)?|кроме\s+|за\s+исключением\s+)'
        r'[«"“]?\s*' + STUDENT_HOUSE_PATTERN,
        text
    ))

    if (
        "общежити" in text
        and bool(re.search(
            r"\b(?:стоим\w*|цен\w*|тариф\w*|сколько|"
            r"плат\w*|оплат\w*)\b", text
        ))
        and excludes_student_house
    ):
        return "ordinary_dormitory"

    return None


# Уточняем порядок кандидатов по признакам их содержания.
# Не используем фиксированные ID чанков или готовые ответы.
def rerank_special_results(intent, results, query=''):

    if intent == "room_suffix":
        symbol = requested_room_suffix(query)
        return sorted(
            results,
            key=lambda chunk: bool(room_suffix_meaning(symbol, chunk["text"])),
            reverse=True,
        )

    normalized = normalize_query(query).casefold()
    dorm = DORM_NUMBER.search(normalized)
    level = re.search(GAS_LEVEL, normalized)
    for chunk in results:

        text = chunk["text"].lower().replace("ё", "е")
        title = chunk.get("title", "").lower()
        score = chunk["rrf_score"]

        if intent in {"dorm_commandant", "dorm_capacity"} and dorm:
            heading = text.partition("\n")[0]
            number = DORM_NUMBER.search(heading)
            detail = r"(?m)^комендант:" if intent == "dorm_commandant" else r"(?m)^количество мест для проживания\b"
            if number and int(number[1]) == int(dorm[1]) and re.search(detail, text):
                score += 0.060

        elif intent == "priority_dormitory":
            if "порядок предоставления общежитий" in text.partition("\n")[0] and re.search(
                r"первоочеред\w*|внеочеред\w*", text,
            ):
                score += 0.060

        elif intent == "dormitory_tariffs":
            heading = text.partition("\n")[0]
            if "стоимость проживания в общежитиях" in heading:
                score += 0.065
            elif "стоимость дополнительных услуг" in heading and re.search(STUDENT_HOUSE_PATTERN, heading):
                score += 0.045

        elif intent == "academic_stipend_award" and level:
            if text.startswith("размер гас") and re.search(rf"(?m)^уровень:\s*{level[1]}\b", text):
                score += 0.032

        elif intent in PRACTICE_OFFICE_PATTERNS:
            office = PRACTICE_OFFICE_PATTERNS[intent]
            other_office = next(pattern for key, pattern in PRACTICE_OFFICE_PATTERNS.items()
                                if key != intent)
            office_lines = [line for line in text.splitlines() if re.search(office, line)]
            if any(re.search(PRACTICE_OFFICE_DETAILS, line) for line in office_lines):
                score += 0.060
            elif office_lines or re.search(office, title):
                score += 0.015
            elif re.search(other_office, text):
                score -= 0.030

        elif intent in DIRECTORY_ENTITIES:
            heading = text.partition("\n")[0]
            has_entity_heading = re.search(DIRECTORY_ENTITIES[intent], heading)
            if has_entity_heading and re.search(DIRECTOR_CARD, text):
                score += 0.060
                if re.search(DIRECTORY_CONTACT, text):
                    score += 0.010
                if intent == "library_director" and re.search(DIRECTORY_HOURS, text):
                    score += 0.008
                if re.search(r"\b(?:график\w*|режим\w*|час\w*)\b", query.lower()):
                    if re.search(DIRECTORY_HOURS, text):
                        score += 0.020

        elif intent == "scholarship_delay":

            # Важны документы именно о задержке выплаты стипендии.
            is_scholarship = "стипенди" in title + " " + text
            has_delay = bool(re.search(PAYMENT_DELAY_PATTERN, text))
            has_contact = bool(re.search(
                r"\b(?:обрат\w*|напис\w*|позвон\w*|"
                r"связ\w*|контакт\w*|телефон\w*)\b", text
            ))

            if is_scholarship and has_delay:
                score += 0.045

                if has_contact:
                    score += 0.015

        elif intent == "class_schedule":

            # Приоритет инструкции по поиску расписания группы,
            # а не общего календарного графика или времени звонков.
            has_schedule = "расписани" in title + " " + text
            has_group = bool(re.search(
                r"\b(?:групп\w*|преподавател\w*)\b", text
            ))
            has_action = bool(re.search(
                r"\b(?:введ\w*|выбер\w*|выбрат\w*)\b", text
            ))

            if has_schedule and has_group and has_action:
                score += 0.050

        elif intent == "ordinary_dormitory":

            # Штрафуем специальные тарифы исключённого общежития.
            mentions_student_house = bool(re.search(
                STUDENT_HOUSE_PATTERN, text
            ))

            has_dormitory = "общежити" in text
            has_tariff = bool(re.search(
                r"\b(?:стоимост\w*|тариф\w*|плат\w*)\b", text
            ))
            has_study_form = bool(re.search(
                r"\b(?:очн\w*|заочн\w*)\b", text
            ))
            has_amount = bool(re.search(
                r"\d[\d\s]*(?:руб|₽)", text
            ))

            if mentions_student_house:
                score -= 0.060

            elif (
                has_dormitory and has_tariff
                and has_study_form and has_amount
            ):
                score += 0.040

        # Сохраняем новую оценку отдельно от косинусного сходства.
        chunk["rerank_score"] = float(score)

    return sorted(
        results,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )


# Дополнительное ранжирование поисковых результатов
def rerank_results(query, results):

    # --------------------------------------------------
    # Дополнительное ранжирование вопросов об общежитиях
    # --------------------------------------------------

    # Проверяем, интересует ли пользователя телефон
    # конкретного общежития.
    phone_query = bool(
        re.search(r"\b(?:телефон\w*|номер телефона|позвон\w*)\b",
                  query.lower())
    )

    # Извлекаем номер общежития из пользовательского запроса.
    dorm_match = re.search(
        r"\bобщежити\w*\s*(?:№|номер|n)?\s*(\d+)\b",
        query.lower()
    )

    # Проверяем, спрашивает ли пользователь именно о паспортисте.
    # В таком случае нельзя отдавать приоритет телефонам общежитий.
    is_passport_query = bool(
        re.search(r"\bпаспортист\w*\b", query.lower())
    )

    # Дополнительное ранжирование карточек общежитий
    # применяем только тогда, когда вопрос НЕ о паспортисте.
    if phone_query and dorm_match and not is_passport_query:

        # Получаем номер нужного общежития.
        dorm_number = dorm_match.group(1)

        for chunk in results:

            # Получаем текст найденного фрагмента.
            text = chunk["text"].lower()

            # Начинаем с исходной оценки RRF.
            score = chunk["rrf_score"]

            # Ищем упоминание именно нужного общежития.
            exact_dorm = bool(
                re.search(
                    rf"\bобщежити\w*\s*(?:№|номер|n)?\s*"
                    rf"0*{re.escape(dorm_number)}\b",
                    text
                )
            )

            # Проверяем наличие телефона во фрагменте.
            has_phone = bool(
                re.search(
                    r"(?:\+7|8)\s*\(?\d{3,5}\)?[\d\s\-()]{5,}",
                    text
                )
            )

            # Проверяем, относится ли информация к паспортисту.
            is_passport_office = "паспортист" in text

            # Повышаем приоритет карточки нужного общежития.
            if exact_dorm and has_phone and not is_passport_office:
                score += 0.060

            # Снижаем приоритет телефонов паспортистов,
            # которые обслуживают несколько общежитий.
            if is_passport_office:
                score -= 0.020

            # Сохраняем итоговую оценку.
            chunk["rerank_score"] = float(score)

        # Возвращаем результаты в новом порядке.
        return sorted(
            results,
            key=lambda chunk: chunk["rerank_score"],
            reverse=True
        )

    # --------------------------------------------------
    # Дополнительное ранжирование вопросов о пересдачах
    # --------------------------------------------------

    # Приводим пользовательский запрос к нижнему регистру.
    query_lower = query.lower()

    # Проверяем, спрашивает ли пользователь именно
    # о записи или регистрации на пересдачу.
    is_retake_registration = (
        bool(re.search(r"\bпересдач\w*\b", query_lower))
        and bool(
            re.search(
                r"\b(?:запис\w*|записат\w*|регистрац\w*)\b",
                query_lower
            )
        )
    )

    if is_retake_registration:

        # Перебираем все найденные фрагменты.
        for chunk in results:

            # Получаем текст фрагмента.
            text = chunk["text"].lower()

            # Используем исходную оценку RRF.
            score = chunk["rrf_score"]

            # Проверяем наличие инструкции о записи.
            has_registration = bool(
                re.search(
                    r"\b(?:запис\w*|записат\w*|регистрац\w*)\b",
                    text
                )
            )

            # Проверяем, относится ли инструкция к пересдачам.
            has_retake = "пересдач" in text

            # Проверяем, указано ли ограничение по срокам.
            has_deadline = (
                "рабочий день" in text
                or "рабочих дней" in text
                or "рабочего дня" in text
            )

            # Повышаем приоритет инструкции,
            # которая соответствует намерению пользователя.
            if has_retake and has_registration:
                score += 0.025

                # Дополнительный приоритет, если во фрагменте
                # указан срок записи на пересдачу.
                if has_deadline:
                    score += 0.015

            # Сохраняем итоговую оценку ранжирования.
            chunk["rerank_score"] = float(score)

        # Сортируем найденные фрагменты по новой оценке.
        return sorted(
            results,
            key=lambda chunk: chunk["rerank_score"],
            reverse=True
        )
    
    # Проверяем дополнительные справочные намерения.
    # Предыдущие правила общежитий и пересдач остаются приоритетными.
    special_intent = detect_special_intent(query)

    if special_intent:
        return rerank_special_results(special_intent, results, query)

    # Для остальных обычных запросов сохраняем порядок RRF.
    if not is_admin_query(query):
        return results

    # Определяем запрашиваемое подразделение
    entities = extract_entity_names(query)

    # Если институт не указан, не пытаемся угадать его
    if not entities:
        return results

    # Проверяем, интересует ли пользователя адрес
    location_query = bool(
        re.search(LOCATION_PATTERN, query.lower())
    )

    # Рассчитываем дополнительную оценку каждого чанка
    for chunk in results:

        text = chunk["text"].lower()

        # Первая строка обычно содержит название объекта
        first_line = text.split("\n")[0].strip()

        # Начинаем с исходной оценки RRF
        rerank_score = chunk["rrf_score"]

        # Проверяем принадлежность к нужному подразделению
        entity_match = matches_entity(chunk, entities)

        # Определяем наличие административной информации
        has_admin = bool(re.search(ADMIN_PATTERN, text))

        # Определяем, является ли чанк описанием кафедры
        is_department = first_line.startswith("кафедра")

        # Проверяем наличие явно указанного адреса дирекции
        has_admin_address = bool(
            re.search(
                r"\bадрес\s+(?:дирекции|деканата)\b",
                text
            )
            or re.search(
                r"\b(?:дирекция|деканат)\s*[,:\-–—]\s*"
                r"(?:каб\.?|ауд\.?|кабинет|аудитория)",
                text
            )
        )

        # Проверяем наличие адреса в чанке
        has_address = bool(
            re.search(
                r"\b(?:адрес|кабинет|каб|аудитория|ауд)\b",
                text
            )
        )

        # Повышаем приоритет нужного подразделения
        if entity_match:
            rerank_score += 0.015

        # Повышаем приоритет административной информации
        # только при совпадении подразделения
        if entity_match and has_admin and not is_department:
            rerank_score += 0.020

        # Для вопросов о местоположении повышаем
        # приоритет чанков с адресом дирекции или деканата
        if location_query and entity_match and not is_department:

            if has_admin_address:
                rerank_score += 0.030

            elif has_admin and has_address:
                rerank_score += 0.010

        # Снижаем приоритет кафедр при запросе о дирекции
        if is_department:
            rerank_score -= 0.020

        # Снижаем приоритет чанков других подразделений
        if not entity_match:
            rerank_score -= 0.015

        # Сохраняем новую оценку отдельно от RRF
        chunk["rerank_score"] = float(rerank_score)

    # Сортируем результаты по дополнительной оценке
    return sorted(
        results,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )


# Инициализируем оба поисковых алгоритма
def initialize_hybrid():

    # Загружаем модель, индекс FAISS и чанки
    model, index, chunks = initialize_retrieval()

    # Создаем индекс BM25
    lexical_index = create_lexical_index(chunks)

    print("Индекс BM25 успешно создан!")
    print("Гибридный поиск готов к работе!")

    return model, index, chunks, lexical_index


# Объединяем результаты двух алгоритмов методом RRF
def hybrid_search(
    query,
    model,
    index,
    chunks,
    lexical_index,
    top_k=5
):

    # Проверяем корректность количества результатов
    if top_k < 1:
        raise ValueError(
            "Количество результатов должно быть больше нуля"
        )
    if not query.strip():
        raise ValueError("Введите поисковый запрос")

    # Расширяем выдачу только для административных запросов
    # и отдельных справочных намерений.
    if is_admin_query(query):
        candidates = max(ADMIN_CANDIDATES, top_k)
    elif detect_special_intent(query):
        candidates = max(SPECIAL_CANDIDATES, top_k)
    else:
        candidates = max(CANDIDATES, top_k)

    query_vector = create_embeddings(model, [normalize_query(query)])
    # Получаем результаты семантического поиска
    semantic_results = search(
        query,
        model,
        index,
        chunks,
        top_k=candidates,
        query_vector=query_vector,
    )

    # Получаем результаты лексического поиска
    lexical_results = lexical_search(
        query,
        lexical_index,
        chunks,
        top_k=candidates
    )

    # Словарь для накопления объединённых оценок
    
    combined = {}

    # Обрабатываем результаты обоих алгоритмов
    for results in [semantic_results, lexical_results]:

        for rank, chunk in enumerate(results, start=1):

            chunk_id = chunk["chunk_id"]

            # Добавляем чанк, если он еще не встречался
            if chunk_id not in combined:

                combined[chunk_id] = chunk.copy()
                combined[chunk_id]["rrf_score"] = 0.0

            # Рассчитываем и добавляем оценку RRF
            combined[chunk_id]["rrf_score"] += (
                1 / (RRF_K + rank)
            )

            # Сохраняем исходную семантическую оценку
            if "score" in chunk:
                combined[chunk_id]["score"] = chunk["score"]

            # Сохраняем исходную оценку BM25
            if "bm25_score" in chunk:
                combined[chunk_id]["bm25_score"] = chunk["bm25_score"]

    # Сортируем чанки по объединенной оценке RRF
    results = sorted(
        combined.values(),
        key=lambda chunk: chunk["rrf_score"],
        reverse=True
    )

    # Выполняем дополнительное ранжирование
    # до отбора итоговых Top-K результатов
    results = rerank_results(query, results)

    # Отбираем Top-K лучших чанков
    results = results[:top_k]

    # Если результатов нет, возвращаем пустой список
    if not results:
        return results

    # Определяем чанки, найденные только алгоритмом BM25
    missing_scores = [
        result for result in results
        if "score" not in result
    ]

    # Рассчитываем недостающие семантические оценки
    if missing_scores:

        # Создаем соответствие между ID чанка
        # и его позицией в индексе FAISS
        chunk_positions = {
            chunk["chunk_id"]: idx
            for idx, chunk in enumerate(chunks)
        }

        # Добавляем недостающие семантические оценки
        for result in missing_scores:

            position = chunk_positions[result["chunk_id"]]

            # Получаем существующий вектор чанка из FAISS
            chunk_vector = index.reconstruct(position)

            # Вычисляем косинусное сходство
            # для нормализованных векторов
            result["score"] = float(
                query_vector[0] @ chunk_vector
            )

    # Возвращаем итоговые результаты гибридного поиска
    return results


# Проверка работы гибридного поиска
if __name__ == "__main__":

    model, index, chunks, lexical_index = initialize_hybrid()

    while True:

        query = input("\nВведите вопрос (или выход): ")

        # Завершаем работу программы
        if query.lower().strip() == "выход":
            break

        # Пропускаем пустые запросы
        if not query.strip():
            continue

        # Выполняем гибридный поиск
        results = hybrid_search(
            query,
            model,
            index,
            chunks,
            lexical_index
        )

        # Выводим найденные чанки
        for number, result in enumerate(results, start=1):

            print(f"\nРезультат № {number}")
            print("ID:", result["chunk_id"])
            print("Заголовок:", result["title"])

            print(
                "Оценка RRF:",
                round(result["rrf_score"], 6)
            )

            # Выводим оценку дополнительного ранжирования
            if "rerank_score" in result:
                print(
                    "Оценка Reranking:",
                    round(result["rerank_score"], 6)
                )

            print(
                "Семантическое сходство:",
                round(result["score"], 4)
            )

            # Выводим оценку BM25, если она существует
            if "bm25_score" in result:
                print(
                    "Оценка BM25:",
                    round(result["bm25_score"], 4)
                )

            print("Текст:", result["text"])
            print("Источник:", result["source"])
