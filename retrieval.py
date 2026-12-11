from embeddings import load_model, create_embeddings
from vector_store import create_index, save_index, load_index, is_index_valid
from data_loader import load_chunks, prepare_texts


# Поиск наиболее релевантных чанков
def search(query, model, index, chunks, top_k=5):

    # Проверяем, что вопрос не пустой
    if not query.strip():
        raise ValueError("Введите поисковый запрос")

    # Преобразуем вопрос пользователя в вектор
    query_vector = create_embeddings(model, [query])

    # Ограничиваем количество результатов размером индекса
    top_k = min(top_k, index.ntotal)

    # Находим наиболее похожие векторы
    scores, indices = index.search(query_vector, top_k)

    results = []

    # Получаем исходные чанки и оценки сходства
    for score, idx in zip(scores[0], indices[0]):
        result = chunks[idx].copy()
        result["score"] = float(score)
        results.append(result)

    return results


# Проверка работы семантического поиска
if __name__ == "__main__":

    # Загружаем модель и базу знаний
    model = load_model()
    chunks = load_chunks()

    # Проверяем актуальность сохраненного индекса
    if is_index_valid():

        index = load_index()
        print("Актуальный индекс загружен!")

    else:

        # Пересоздаем индекс, если база знаний изменилась
        print("Индекс отсутствует или устарел. Создаем новый...")

        embeddings = create_embeddings(model, prepare_texts(chunks))
        index = create_index(embeddings)
        save_index(index)

        print("Новый индекс создан и сохранен!")

    print("\nПоисковый модуль готов к работе!")

    # Позволяем вводить несколько вопросов подряд
    while True:
        query = input("\nВведите вопрос (или выход): ")

        if query.lower().strip() == "выход":
            break

        if not query.strip():
            continue

        results = search(query, model, index, chunks)

        # Выводим найденные фрагменты
        for number, result in enumerate(results, start=1):
            print(f"\nРезультат № {number}")
            print("ID:", result["chunk_id"])
            print("Заголовок:", result["title"])
            print("Сходство:", round(result["score"], 4))
            print("Текст:", result["text"])
            print("Источник:", result["source"])