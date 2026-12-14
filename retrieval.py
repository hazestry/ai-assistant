from embeddings import load_model, create_embeddings
from vector_store import create_index, save_index, load_index, is_index_valid
from data_loader import load_chunks, prepare_texts
from query_processing import normalize_query

# Инициализация поискового модуля
def initialize_retrieval():

    # Загружаем модель и базу знаний
    model = load_model()
    chunks = load_chunks()

    # Проверяем актуальность индекса
    if is_index_valid():
        index = load_index()
        print("Актуальный индекс загружен!")

    else:
        print("Индекс отсутствует или устарел. Создаем новый...")

        embeddings = create_embeddings(model, prepare_texts(chunks))
        index = create_index(embeddings)
        save_index(index)

        print("Новый индекс создан и сохранен!")

    return model, index, chunks


# Поиск наиболее релевантных чанков
def search(query, model, index, chunks, top_k=5):

    # Проверяем корректность запроса
    if not query.strip():
        raise ValueError("Введите поисковый запрос")

    if top_k < 1:
        raise ValueError("Количество результатов должно быть больше нуля")

    # Нормализуем сокращения и разговорные выражения
    normalized_query = normalize_query(query)

    # Преобразуем обработанный запрос в вектор
    query_vector = create_embeddings(model, [normalized_query])

    # Ограничиваем количество результатов
    top_k = min(top_k, index.ntotal)

    # Находим наиболее похожие векторы
    scores, indices = index.search(query_vector, top_k)

    results = []

    # Получаем чанки и оценки сходства
    for score, idx in zip(scores[0], indices[0]):
        result = chunks[idx].copy()
        result["score"] = float(score)
        results.append(result)

    return results


# Проверка работы поискового модуля
if __name__ == "__main__":

    model, index, chunks = initialize_retrieval()

    print("\nПоисковый модуль готов к работе!")

    while True:
        query = input("\nВведите вопрос (или выход): ")

        if query.lower().strip() == "выход":
            break

        if not query.strip():
            continue

        results = search(query, model, index, chunks)

        # Вывод результатов поиска
        for number, result in enumerate(results, start=1):
            print(f"\nРезультат № {number}")
            print("ID:", result["chunk_id"])
            print("Заголовок:", result["title"])
            print("Сходство:", round(result["score"], 4))
            print("Текст:", result["text"])
            print("Источник:", result["source"])