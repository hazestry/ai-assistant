import re

from retrieval import initialize_retrieval, search
from lexical_search import create_lexical_index, lexical_search
from embeddings import create_embeddings
from query_processing import normalize_query


# Константа метода объединения результатов RRF
RRF_K = 60

# Стандартное количество кандидатов
CANDIDATES = 20

# Расширенное количество кандидатов для запросов
# о руководстве учебных подразделений
ADMIN_CANDIDATES = 50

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

    # Для административных запросов расширяем
    # количество поисковых кандидатов
    candidates = (
        ADMIN_CANDIDATES
        if is_admin_query(query)
        else CANDIDATES
    )

    # Получаем результаты семантического поиска
    semantic_results = search(
        query,
        model,
        index,
        chunks,
        top_k=candidates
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

        # Получаем вектор нормализованного запроса
        normalized_query = normalize_query(query)

        query_vector = create_embeddings(
            model, [normalized_query]
        )[0]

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
                query_vector @ chunk_vector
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