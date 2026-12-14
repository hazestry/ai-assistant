import json
from pathlib import Path
from statistics import mean

from retrieval import initialize_retrieval, search
from metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    hit_at_k
)

# Пути к тестовым данным и результатам
BASE_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = BASE_DIR / "data" / "benchmark"
RESULTS_DIR = BASE_DIR / "data" / "retrieval_results"

# Полный benchmark команды из 100 вопросов
BENCHMARK_FILES = [
    "benchmark_1_1-1_3.jsonl",
    "benchmark_2_1-2_3.jsonl",
    "benchmark_3_1-3_2.jsonl",
    "benchmark_4_1-4_2.jsonl"
]

# Количество возвращаемых чанков
TOP_K = 5


# Загрузка тестовых вопросов
def load_benchmark():

    questions = []

    for filename in BENCHMARK_FILES:

        file_path = BENCHMARK_DIR / filename

        with file_path.open("r", encoding="utf-8-sig") as file:

            for line in file:

                if line.strip():
                    questions.append(json.loads(line))

    return questions


# Тестирование поискового модуля
def evaluate_retrieval():

    benchmark = load_benchmark()

    print("Количество тестовых вопросов:", len(benchmark))

    # Загружаем модель, индекс и базу знаний один раз
    model, index, chunks = initialize_retrieval()

    results = []

    for number, row in enumerate(benchmark, start=1):

        question = row["question"]
        relevant_ids = row["relevant_chunk_ids"]

        print(f"[{number}/{len(benchmark)}] {question}")

        # Выполняем семантический поиск
        retrieved = search(
            question,
            model,
            index,
            chunks,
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
            "max_score": max(
                (chunk["score"] for chunk in retrieved),
                default=None
            )
        }

        # Рассчитываем метрики при наличии эталонных чанков
        if relevant_ids:

            result["recall"] = recall_at_k(
                retrieved_ids, relevant_ids, TOP_K
            )

            result["precision"] = precision_at_k(
                retrieved_ids, relevant_ids, TOP_K
            )

            result["reciprocal_rank"] = reciprocal_rank(
                retrieved_ids[:TOP_K], relevant_ids
            )

            result["hit"] = hit_at_k(
                retrieved_ids, relevant_ids, TOP_K
            )

        else:

            # Такие вопросы исследуем отдельно
            result["recall"] = None
            result["precision"] = None
            result["reciprocal_rank"] = None
            result["hit"] = None

        results.append(result)

    return results


# Расчет итоговых средних значений
def calculate_summary(results):

    # Учитываем вопросы с размеченными релевантными чанками
    evaluated = [
        row for row in results
        if row["relevant_chunk_ids"]
    ]

    summary = {
        "top_k": TOP_K,
        "total_questions": len(results),
        "evaluated_questions": len(evaluated),
        "questions_without_relevant_chunks":
            len(results) - len(evaluated),

        "recall_at_k": mean(
            row["recall"] for row in evaluated
        ) if evaluated else None,

        "precision_at_k": mean(
            row["precision"] for row in evaluated
        ) if evaluated else None,

        "mrr_at_k": mean(
            row["reciprocal_rank"] for row in evaluated
        ) if evaluated else None,

        "hit_rate_at_k": mean(
            row["hit"] for row in evaluated
        ) if evaluated else None
    }

    return summary


# Сохранение результатов тестирования
def save_results(results, summary):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Подробные результаты каждого вопроса
    results_path = RESULTS_DIR / "retrieval_results.jsonl"

    with results_path.open("w", encoding="utf-8") as file:

        for row in results:

            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    # Общие показатели качества поиска
    summary_path = RESULTS_DIR / "retrieval_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:

        json.dump(
            summary, file,
            ensure_ascii=False,
            indent=4
        )


# Запуск тестирования
if __name__ == "__main__":

    results = evaluate_retrieval()

    summary = calculate_summary(results)

    save_results(results, summary)

    print("\n--- РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ ---")

    print("Top-K:", TOP_K)
    print("Всего вопросов:", summary["total_questions"])
    print("Оценено вопросов:", summary["evaluated_questions"])

    print(
        "Без релевантных чанков:",
        summary["questions_without_relevant_chunks"]
    )

    if summary["evaluated_questions"]:

        print(f"Recall@{TOP_K}: {summary['recall_at_k']:.2%}")

        print(f"Precision@{TOP_K}: {summary['precision_at_k']:.2%}")

        print(f"MRR@{TOP_K}: {summary['mrr_at_k']:.4f}")

        print(f"HitRate@{TOP_K}: {summary['hit_rate_at_k']:.2%}")

    print("\nРезультаты сохранены в:", RESULTS_DIR)