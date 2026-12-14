from retrieval import initialize_retrieval, search
from lexical_search import create_lexical_index, lexical_search
from embeddings import create_embeddings
from query_processing import normalize_query


# Константа метода объединения результатов RRF
RRF_K = 60

# Количество кандидатов от каждого поискового алгоритма
CANDIDATES = 20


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

    # Получаем результаты семантического поиска
    semantic_results = search(
        query,
        model,
        index,
        chunks,
        top_k=CANDIDATES
    )

    # Получаем результаты лексического поиска
    lexical_results = lexical_search(
        query,
        lexical_index,
        chunks,
        top_k=CANDIDATES
    )

    # Словарь для накопления объединенных оценок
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

    # Сортируем чанки по объединенной оценке
    results = sorted(
        combined.values(),
        key=lambda chunk: chunk["rrf_score"],
        reverse=True
    )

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