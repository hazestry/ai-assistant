import json
from statistics import mean

from evaluate_retrieval import RESULTS_DIR, TOP_K
# Используем результаты обновленного гибридного поиска
RESULTS_DIR = RESULTS_DIR.parent / "retrieval_results_hybrid"
from metrics import recall_at_k, reciprocal_rank, hit_at_k

# Исследуемые значения порога релевантности
THRESHOLDS = [
    None, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70
]


# Загружаем результаты предыдущего тестирования
def load_results():

    file_path = RESULTS_DIR / "retrieval_results.jsonl"

    with file_path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# Исследование порогов релевантности
def experiment_threshold():

    results = load_results()
    summary = []

    for threshold in THRESHOLDS:

        recalls = []
        precisions = []
        reciprocal_ranks = []
        hits = []
        chunk_counts = []

        empty_contexts = 0
        negative_total = 0
        negative_rejected = 0

        for row in results:

            relevant_ids = row["relevant_chunk_ids"]

            # Отбираем чанки с учетом порога
            filtered = [
                chunk for chunk in row["retrieved_chunks"]
                if threshold is None
                or chunk["score"] >= threshold
            ]

            retrieved_ids = [
                chunk["chunk_id"] for chunk in filtered
            ]

            chunk_counts.append(len(retrieved_ids))

            # Проверяем, остались ли чанки после фильтрации
            if not retrieved_ids:
                empty_contexts += 1

            # Вопросы без эталонных чанков оцениваем отдельно
            if not relevant_ids:

                negative_total += 1

                if not retrieved_ids:
                    negative_rejected += 1

                continue

            # Количество найденных релевантных чанков
            found = set(retrieved_ids) & set(relevant_ids)

            # Рассчитываем метрики
            recalls.append(
                recall_at_k(retrieved_ids, relevant_ids, TOP_K)
            )

            # Точность фактически оставшегося контекста
            precisions.append(
                len(found) / len(retrieved_ids)
                if retrieved_ids else 0.0
            )

            reciprocal_ranks.append(
                reciprocal_rank(retrieved_ids, relevant_ids)
            )

            hits.append(
                hit_at_k(retrieved_ids, relevant_ids, TOP_K)
            )

        # Сохраняем итоговые показатели для текущего порога
        summary.append({
            "threshold": threshold,
            "evaluated_questions": len(recalls),
            "recall_at_k": mean(recalls),
            "context_precision": mean(precisions),
            "mrr_at_k": mean(reciprocal_ranks),
            "hit_rate_at_k": mean(hits),
            "average_chunks": mean(chunk_counts),
            "empty_contexts": empty_contexts,
            "negative_total": negative_total,
            "negative_rejected": negative_rejected
        })

    return summary


# Сохранение результатов эксперимента
def save_experiment(summary):

    output_path = RESULTS_DIR / "threshold_experiment.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            summary, file,
            ensure_ascii=False,
            indent=4
        )

    print("\nРезультаты сохранены:", output_path)


# Запуск эксперимента
if __name__ == "__main__":

    summary = experiment_threshold()

    print("\n--- СРАВНЕНИЕ ПОРОГОВ РЕЛЕВАНТНОСТИ ---")
    print("-" * 100)

    print(
        f"{'Порог':<12}"
        f"{'Recall':<12}"
        f"{'Precision':<12}"
        f"{'MRR':<12}"
        f"{'HitRate':<12}"
        f"{'Чанков':<12}"
        f"{'Пустых':<12}"
        f"{'Отсечено':<12}"
    )

    print("-" * 100)

    for row in summary:

        threshold = (
            "Без порога"
            if row["threshold"] is None
            else str(row["threshold"])
        )

        rejected = (
            f"{row['negative_rejected']}/"
            f"{row['negative_total']}"
        )

        print(
            f"{threshold:<12}"
            f"{row['recall_at_k']:<12.2%}"
            f"{row['context_precision']:<12.2%}"
            f"{row['mrr_at_k']:<12.4f}"
            f"{row['hit_rate_at_k']:<12.2%}"
            f"{row['average_chunks']:<12.2f}"
            f"{row['empty_contexts']:<12}"
            f"{rejected:<12}"
        )

    print("-" * 100)

    save_experiment(summary)