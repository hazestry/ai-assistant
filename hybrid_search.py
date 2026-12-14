from retrieval import initialize_retrieval, search
from lexical_search import create_lexical_index, lexical_search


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

    # Возвращаем Top-K лучших результатов
    return results[:top_k]


# Проверка работы гибридного поиска
if __name__ == "__main__":

    model, index, chunks, lexical_index = initialize_hybrid()

    while True:

        query = input("\nВведите вопрос (или выход): ")

        if query.lower().strip() == "выход":
            break

        if not query.strip():
            continue

        results = hybrid_search(
            query,
            model,
            index,
            chunks,
            lexical_index
        )

        for number, result in enumerate(results, start=1):

            print(f"\nРезультат № {number}")
            print("ID:", result["chunk_id"])
            print("Заголовок:", result["title"])
            print("Оценка RRF:", round(result["rrf_score"], 6))
            print("Текст:", result["text"])
            print("Источник:", result["source"])