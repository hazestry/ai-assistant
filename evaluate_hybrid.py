import json

from hybrid_search import initialize_hybrid, hybrid_search

from evaluate_retrieval import (
    load_benchmark,
    calculate_summary,
    RESULTS_DIR,
    TOP_K
)

from metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    hit_at_k
)


# Отдельная папка для результатов гибридного поиска
HYBRID_RESULTS_DIR = RESULTS_DIR.parent / "retrieval_results_hybrid"


# Автоматизированное тестирование гибридного поиска
def evaluate_hybrid():

    # Загружаем полный benchmark
    benchmark = load_benchmark()

    print("Количество тестовых вопросов:", len(benchmark))

    # Инициализируем семантический и лексический поиск
    model, index, chunks, lexical_index = initialize_hybrid()

    results = []

    for number, row in enumerate(benchmark, start=1):

        question = row["question"]
        relevant_ids = row["relevant_chunk_ids"]

        print(f"[{number}/{len(benchmark)}] {question}")

        # Выполняем гибридный поиск
        retrieved = hybrid_search(
            question,
            model,
            index,
            chunks,
            lexical_index,
            top_k=TOP_K
        )

        # Получаем идентификаторы найденных чанков
        retrieved_ids = [
            chunk["chunk_id"] for chunk in retrieved
        ]

        # Сохраняем информацию о тестовом сценарии
        result = {
            "id": row["id"],
            "category": row["category"],
            "question": question,
            "answerable": row["answerable"],
            "expected_answer": row["expected_answer"],
            "relevant_chunk_ids": relevant_ids,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_chunks": retrieved,
            "max_rrf_score": max(
                (chunk["rrf_score"] for chunk in retrieved),
                default=None
            )
        }

        # Рассчитываем метрики качества поиска
        if relevant_ids:

            result["recall"] = recall_at_k(
                retrieved_ids, relevant_ids, TOP_K
            )

            result["precision"] = precision_at_k(
                retrieved_ids, relevant_ids, TOP_K
            )

            result["reciprocal_rank"] = reciprocal_rank(
                retrieved_ids, relevant_ids
            )

            result["hit"] = hit_at_k(
                retrieved_ids, relevant_ids, TOP_K
            )

        else:

            # Сценарии без эталонных чанков
            # не включаются в расчет основных метрик
            result["recall"] = None
            result["precision"] = None
            result["reciprocal_rank"] = None
            result["hit"] = None

        results.append(result)

    return results


# Сохраняем результаты эксперимента
def save_hybrid_results(results, summary):

    HYBRID_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_path = (
        HYBRID_RESULTS_DIR / "retrieval_results.jsonl"
    )

    summary_path = (
        HYBRID_RESULTS_DIR / "retrieval_summary.json"
    )

    # Сохраняем результаты каждого вопроса
    with results_path.open("w", encoding="utf-8") as file:

        for row in results:

            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    # Сохраняем итоговые метрики
    with summary_path.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )


if __name__ == "__main__":

    results = evaluate_hybrid()

    summary = calculate_summary(results)

    save_hybrid_results(results, summary)

    print("\n--- РЕЗУЛЬТАТЫ ГИБРИДНОГО ПОИСКА ---")

    print("Top-K:", TOP_K)

    print("Всего вопросов:",
          summary["total_questions"])

    print("Оценено вопросов:",
          summary["evaluated_questions"])

    print("Без релевантных чанков:",
          summary["questions_without_relevant_chunks"])

    print(f"Recall@{TOP_K}: "
          f"{summary['recall_at_k']:.2%}")

    print(f"Precision@{TOP_K}: "
          f"{summary['precision_at_k']:.2%}")

    print(f"MRR@{TOP_K}: "
          f"{summary['mrr_at_k']:.4f}")

    print(f"HitRate@{TOP_K}: "
          f"{summary['hit_rate_at_k']:.2%}")

    print("\nРезультаты сохранены в:",
          HYBRID_RESULTS_DIR)