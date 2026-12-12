# Полнота поиска
def recall_at_k(retrieved_ids, relevant_ids, k):

    # Находим общие элементы двух множеств
    found = set(retrieved_ids[:k]) & set(relevant_ids)

    # Если релевантных чанков нет, метрика не рассчитывается
    if not relevant_ids:
        return None

    return len(found) / len(set(relevant_ids))


# Точность поиска
def precision_at_k(retrieved_ids, relevant_ids, k):

    found = set(retrieved_ids[:k]) & set(relevant_ids)

    return len(found) / k


# Обратный ранг первого релевантного чанка
def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# Наличие хотя бы одного релевантного чанка
def hit_at_k(retrieved_ids, relevant_ids, k):

    found = set(retrieved_ids[:k]) & set(relevant_ids)

    return int(bool(found))


# Проверка работы метрик
if __name__ == "__main__":

    relevant_ids = ["A", "B", "C"]
    retrieved_ids = ["D", "A", "E", "B", "F"]

    k = 5

    print("Recall@5:", round(
        recall_at_k(retrieved_ids, relevant_ids, k), 4))

    print("Precision@5:", round(
        precision_at_k(retrieved_ids, relevant_ids, k), 4))

    print("Reciprocal Rank:", reciprocal_rank(
        retrieved_ids, relevant_ids))

    print("Hit@5:", hit_at_k(
        retrieved_ids, relevant_ids, k))