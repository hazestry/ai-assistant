import json
from statistics import mean

from retrieval import initialize_retrieval, search
from evaluate_retrieval import load_benchmark, RESULTS_DIR
from metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    hit_at_k
)

# Исследуемые значения Top-K
K_VALUES = [1, 3, 5, 10]


def experiment_top_k():

    benchmark = load_benchmark()

    # Отбираем вопросы с эталонными релевантными чанками
    benchmark = [
        row for row in benchmark
        if row["relevant_chunk_ids"]
    ]

    print("Количество оцениваемых вопросов:", len(benchmark))

    # Загружаем модель, индекс и базу знаний один раз
    model, index, chunks = initialize_retrieval()

    # Словарь для хранения результатов каждого эксперимента
    results = {k: [] for k in K_VALUES}

    for number, row in enumerate(benchmark, start=1):

        question = row["question"]
        relevant_ids = row["relevant_chunk_ids"]

        print(f"[{number}/{len(benchmark)}] {question}")

        # Выполняем поиск один раз с максимальным Top-K
        retrieved = search(
            question,
            model,
            index,
            chunks,
            top_k=max(K_VALUES)
        )

        retrieved_ids = [
            chunk["chunk_id"] for chunk in retrieved
        ]

        # Рассчитываем метрики для каждого значения k
        for k in K_VALUES:

            results[k].append({
                "recall": recall_at_k(
                    retrieved_ids, relevant_ids, k
                ),
                "precision": precision_at_k(
                    retrieved_ids, relevant_ids, k
                ),
                "reciprocal_rank": reciprocal_rank(
                    retrieved_ids[:k], relevant_ids
                ),
                "hit": hit_at_k(
                    retrieved_ids, relevant_ids, k
                )
            })

    summary = []

    # Рассчитываем средние значения метрик
    for k in K_VALUES:

        rows = results[k]

        summary.append({
            "top_k": k,
            "evaluated_questions": len(rows),
            "recall_at_k": mean(
                row["recall"] for row in rows
            ),
            "precision_at_k": mean(
                row["precision"] for row in rows
            ),
            "mrr_at_k": mean(
                row["reciprocal_rank"] for row in rows
            ),
            "hit_rate_at_k": mean(
                row["hit"] for row in rows
            )
        })

    return summary


# Сохранение результатов эксперимента
def save_experiment(summary):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "top_k_experiment.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            summary, file,
            ensure_ascii=False,
            indent=4
        )

    print("\nРезультаты сохранены:", output_path)


# Запуск эксперимента
if __name__ == "__main__":

    summary = experiment_top_k()

    print("\n--- СРАВНЕНИЕ TOP-K ---")
    print("-" * 65)

    print(
        f"{'Top-K':<8}"
        f"{'Recall':<14}"
        f"{'Precision':<14}"
        f"{'MRR':<14}"
        f"{'HitRate':<14}"
    )

    print("-" * 65)

    for row in summary:

        print(
            f"{row['top_k']:<8}"
            f"{row['recall_at_k']:<14.2%}"
            f"{row['precision_at_k']:<14.2%}"
            f"{row['mrr_at_k']:<14.4f}"
            f"{row['hit_rate_at_k']:<14.2%}"
        )

    print("-" * 65)

    save_experiment(summary)