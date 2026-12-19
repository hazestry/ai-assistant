import re
from functools import lru_cache

from rank_bm25 import BM25Okapi
from snowballstemmer import stemmer

from data_loader import load_chunks, prepare_texts
from query_processing import normalize_query


_stem_word = lru_cache(maxsize=16_000)(stemmer("russian").stemWord)


# Разбиваем текст на отдельные слова и числа
def tokenize(text):

    text = text.lower().replace("ё", "е")

    return [_stem_word(word) for word in re.findall(r"\w+", text)]


# Создаем индекс для лексического поиска
def create_lexical_index(chunks):

    # Объединяем заголовок и текст каждого чанка
    texts = prepare_texts(chunks)

    # Выполняем токенизацию всех текстов
    tokenized_texts = [tokenize(text) for text in texts]

    # Создаем индекс BM25
    return BM25Okapi(tokenized_texts)


# Выполняем поиск по ключевым словам
def lexical_search(query, lexical_index, chunks, top_k=10):

    # Нормализуем пользовательский запрос
    query = normalize_query(query)

    # Разбиваем запрос на токены
    tokens = tokenize(query)

    # Рассчитываем оценки релевантности всех чанков
    scores = lexical_index.get_scores(tokens)

    # Сортируем индексы чанков по убыванию оценки
    sorted_indices = scores.argsort()[::-1]

    results = []

    for idx in sorted_indices[:top_k]:

        # Пропускаем чанки без положительной оценки
        if scores[idx] <= 0:
            continue

        # Сохраняем информацию о найденном чанке
        result = chunks[idx].copy()

        result["bm25_score"] = float(scores[idx])

        results.append(result)

    return results


# Проверяем работу лексического поиска
if __name__ == "__main__":

    chunks = load_chunks()

    lexical_index = create_lexical_index(chunks)

    print("Индекс BM25 успешно создан!")
    print("Количество чанков:", len(chunks))

    while True:

        query = input("\nВведите вопрос (или выход): ")

        if query.lower().strip() == "выход":
            break

        if not query.strip():
            continue

        results = lexical_search(
            query,
            lexical_index,
            chunks,
            top_k=5
        )

        if not results:
            print("Совпадений не найдено.")
            continue

        for number, result in enumerate(results, start=1):

            print(f"\nРезультат № {number}")
            print("ID:", result["chunk_id"])
            print("Заголовок:", result["title"])
            print("Оценка BM25:", round(result["bm25_score"], 4))
            print("Текст:", result["text"])
            print("Источник:", result["source"])