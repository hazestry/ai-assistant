
import json
from pathlib import Path
from collections import Counter

from retrieval import initialize_retrieval, search
from generation import generate_answer
from llm import check_ollama

from metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    hit_at_k
)


PROJECT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = PROJECT_DIR / "data" / "benchmark"

RESULTS_PATH = BENCHMARK_DIR / "evaluation_results.jsonl"
SUMMARY_PATH = BENCHMARK_DIR / "evaluation_summary.json"

TOP_K = 5

BENCHMARK_FILES = [
    "benchmark_1_1-1_3.jsonl",
    "benchmark_2_1-2_3.jsonl",
    "benchmark_3_1-3_2.jsonl",
    "benchmark_4_1-4_2.jsonl",
]


def load_benchmark():
    """Загружает только файлы с тестовыми сценариями."""
    rows = []
    used_ids = set()

    for filename in BENCHMARK_FILES:
        file_path = BENCHMARK_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Не найден файл benchmark: {file_path}"
            )

        with file_path.open(encoding="utf-8-sig") as file:
            for number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Ошибка JSON: {filename}, строка {number}: {error}"
                    ) from error

                required_fields = [
                    "id",
                    "question",
                    "answerable",
                    "expected_answer",
                    "relevant_chunk_ids"
                ]

                missing = [
                    field for field in required_fields
                    if field not in row
                ]

                if missing:
                    raise ValueError(
                        f"{filename}, строка {number}: "
                        f"отсутствуют поля {missing}"
                    )

                test_id = row["id"]

                if test_id in used_ids:
                    raise ValueError(
                        f"Повторяется ID теста: {test_id}"
                    )

                used_ids.add(test_id)
                row["_benchmark_file"] = filename
                rows.append(row)

    return rows


def get_relevant_ids(row):
    """Возвращает размеченные ID релевантных фрагментов."""
    ids = row.get("relevant_chunk_ids")

    if not isinstance(ids, list):
        return None

    return list(dict.fromkeys(
        str(chunk_id) for chunk_id in ids if chunk_id
    ))


def calculate_retrieval_metrics(retrieved, relevant_ids):
    """Рассчитывает метрики поиска для одного теста."""
    if not relevant_ids:
        return {
            "recall_at_k": None,
            "precision_at_k": None,
            "mrr_at_k": None,
            "hit_rate_at_k": None
        }

    retrieved_ids = [
        str(chunk.get("chunk_id"))
        for chunk in retrieved
        if chunk.get("chunk_id") is not None
    ][:TOP_K]

    return {
        "recall_at_k": recall_at_k(
            retrieved_ids, relevant_ids, TOP_K
        ),
        "precision_at_k": precision_at_k(
            retrieved_ids, relevant_ids, TOP_K
        ),
        "mrr_at_k": reciprocal_rank(
            retrieved_ids, relevant_ids
        ),
        "hit_rate_at_k": hit_at_k(
            retrieved_ids, relevant_ids, TOP_K
        )
    }


def save_results(results):
    """Сохраняет результаты каждого теста в JSONL."""
    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )


def calculate_summary(results):
    """Формирует общую статистику тестирования."""
    successful = [
        row for row in results
        if row["error"] is None
    ]

    answerable = [
        row for row in successful
        if row["answerable"] is True
    ]

    unanswerable = [
        row for row in successful
        if row["answerable"] is False
    ]

    answered = [
        row for row in successful
        if row["status"] == "answered"
    ]

    refused = [
        row for row in successful
        if row["status"] == "insufficient_context"
    ]

    # В метрики поиска включаем только тесты
    # с непустой разметкой relevant_chunk_ids.
    retrieval_checked = [
        row for row in successful
        if row["relevant_chunk_ids"]
    ]

    def average_metric(metric_name):
        values = [
            row["retrieval_metrics"][metric_name]
            for row in retrieval_checked
            if row["retrieval_metrics"][metric_name] is not None
        ]

        return (
            sum(values) / len(values)
            if values else None
        )

    category_status = {}

    for row in successful:
        category = row.get("category") or "без категории"

        category_status.setdefault(category, Counter())
        category_status[category][row["status"]] += 1

    return {
        "total_tests": len(results),
        "successful_tests": len(successful),
        "errors": len(results) - len(successful),

        "answerable_tests": len(answerable),
        "answerable_answered": sum(
            row["status"] == "answered"
            for row in answerable
        ),

        "unanswerable_tests": len(unanswerable),
        "unanswerable_refused": sum(
            row["status"] == "insufficient_context"
            for row in unanswerable
        ),

        "answered_total": len(answered),
        "refused_total": len(refused),

        "top_k": TOP_K,
        "retrieval_checked": len(retrieval_checked),

        "retrieval_recall_at_k": average_metric("recall_at_k"),
        "retrieval_precision_at_k": average_metric("precision_at_k"),
        "retrieval_mrr_at_k": average_metric("mrr_at_k"),
        "retrieval_hit_rate_at_k": average_metric("hit_rate_at_k"),

        "status_by_category": {
            category: dict(counter)
            for category, counter in category_status.items()
        }
    }


def main():
    print("Проверяем подключение к Ollama...")
    check_ollama()

    print("\nЗагружаем benchmark...")
    benchmark = load_benchmark()

    print(f"Всего тестов: {len(benchmark)}")

    print("\nЗагружаем базу знаний и поисковую систему...")
    model, index, chunks = initialize_retrieval()

    print("\nНачинаем тестирование...\n")

    results = []

    for number, row in enumerate(benchmark, start=1):
        question = row["question"]
        relevant_ids = get_relevant_ids(row)

        print(
            f"[{number}/{len(benchmark)}] "
            f"{row['id']}: {question}"
        )

        retrieved = []
        answer = None
        status = "error"
        sources = []
        error_message = None
        raw_answer = None

        try:
            retrieved = search(
                query=question,
                model=model,
                index=index,
                chunks=chunks,
                top_k=TOP_K
            )

            result = generate_answer(question, retrieved)

            answer = result.get("answer")
            status = result.get("status", "unknown")
            sources = result.get("sources", [])
            raw_answer = result.get("raw_answer", answer)

        except Exception as error:
            error_message = str(error)
            print("ОШИБКА:", error)

        retrieval_metrics = calculate_retrieval_metrics(
            retrieved, relevant_ids
        )

        output = {
            "id": row["id"],
            "benchmark_file": row["_benchmark_file"],
            "category": row.get("category"),
            "question": question,
            "answerable": row["answerable"],
            "expected_answer": row["expected_answer"],

            "relevant_chunk_ids": relevant_ids,

            "answer": answer,
            "status": status,
            "sources": sources,
            "raw_answer": raw_answer,            

            "retrieval_metrics": retrieval_metrics,

            "retrieved_chunks": [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "title": chunk.get("title"),
                    "score": chunk.get("score"),
                    "text": chunk.get("text"),
                    "source": chunk.get("source")
                }
                for chunk in retrieved
            ],

            "error": error_message
        }

        results.append(output)

        print("Статус:", status)
        print("Найденные ID:", [
            chunk.get("chunk_id") for chunk in retrieved
        ])
        print()

    save_results(results)

    summary = calculate_summary(results)

    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("=" * 45)
    print("ИТОГИ ТЕСТИРОВАНИЯ")
    print("=" * 45)

    print(f"Всего тестов: {summary['total_tests']}")
    print(f"Успешно выполнено: {summary['successful_tests']}")
    print(f"Ошибок: {summary['errors']}")

    print("\nГенерация:")
    print(
        f"Вопросы с ответом в базе: "
        f"{summary['answerable_tests']}"
    )
    print(
        f"Модель ответила: "
        f"{summary['answerable_answered']}"
    )
    print(
        f"Вопросы без ответа в базе: "
        f"{summary['unanswerable_tests']}"
    )
    print(
        f"Модель отказала: "
        f"{summary['unanswerable_refused']}"
    )

    print(f"\nМетрики поиска при k={TOP_K}:")
    print(
        f"Recall@{TOP_K}: "
        f"{summary['retrieval_recall_at_k']}"
    )
    print(
        f"Precision@{TOP_K}: "
        f"{summary['retrieval_precision_at_k']}"
    )
    print(
        f"MRR@{TOP_K}: "
        f"{summary['retrieval_mrr_at_k']}"
    )
    print(
        f"HitRate@{TOP_K}: "
        f"{summary['retrieval_hit_rate_at_k']}"
    )

    print("\nРезультаты сохранены:")
    print(RESULTS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
