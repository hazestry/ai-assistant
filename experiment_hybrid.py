import json
from statistics import mean

from hybrid_search import initialize_hybrid, hybrid_search
from evaluate_retrieval import load_benchmark, RESULTS_DIR
from metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    hit_at_k
)

# Исследуемые значения Top-K
K_VALUES = [1, 3, 5, 10]

# Папка для результатов эксперимента
OUTPUT_DIR = RESULTS_DIR.parent / "retrieval_results_hybrid"


def run_experiment():

    # Загружаем вопросы с эталонными чанками
    benchmark = [
        row for row in load_benchmark()
        if row["relevant_chunk_ids"]
    ]

    model, index, chunks, lexical_index = initialize_hybrid()

    # Списки метрик для каждого значения Top-K
    scores = {k: [] for k in K_VALUES}

    for number, row in enumerate(benchmark, start=1):

        print(f"[{number}/{len(benchmark)}] {row['question']}")

        # Один раз получаем 10 лучших чанков
        retrieved = hybrid_search(
            row["question"],
            model,
            index,
            chunks,
            lexical_index,
            top_k=max(K_VALUES)
        )

        retrieved_ids = [
            chunk["chunk_id"] for chunk in retrieved
        ]

        relevant_ids = row["relevant_chunk_ids"]

        # Рассчитываем метрики для каждого Top-K
        for k in K_VALUES:

            scores[k].append({
                "recall": recall_at_k(
                    retrieved_ids, relevant_ids, k
                ),
                "precision": precision_at_k(
                    retrieved_ids, relevant_ids, k
                ),
                "mrr": reciprocal_rank(
                    retrieved_ids[:k], relevant_ids
                ),
                "hit": hit_at_k(
                    retrieved_ids, relevant_ids, k
                )
            })

    summary = []

    # Рассчитываем средние значения метрик
    for k in K_VALUES:

        rows = scores[k]

        summary.append({
            "top_k": k,
            "evaluated_questions": len(rows),
            "recall_at_k": mean(r["recall"] for r in rows),
            "precision_at_k": mean(r["precision"] for r in rows),
            "mrr_at_k": mean(r["mrr"] for r in rows),
            "hit_rate_at_k": mean(r["hit"] for r in rows)
        })

    # Сохраняем результаты
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "top_k_experiment.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=4)

    # Выводим сравнительную таблицу
    print("\n--- TOP-K ГИБРИДНОГО ПОИСКА ---")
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
    print("\nРезультаты сохранены:", output_path)


if __name__ == "__main__":
    run_experiment()