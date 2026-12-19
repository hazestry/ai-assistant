"""Оценка генерации на гибридном поиске без перезаписи baseline-результатов."""

import json
from collections import Counter
from pathlib import Path

from generation import generate_answer
from hybrid_search import initialize_hybrid, hybrid_search
from llm import check_ollama
from metrics import recall_at_k, precision_at_k, reciprocal_rank, hit_at_k

PROJECT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = PROJECT_DIR / "data" / "benchmark"
RESULTS_PATH = BENCHMARK_DIR / "evaluation_results_hybrid.jsonl"
SUMMARY_PATH = BENCHMARK_DIR / "evaluation_summary_hybrid.json"
TOP_K = 5
EXPECTED_TEST_COUNT = 100
BENCHMARK_FILES = [
    "benchmark_1_1-1_3.jsonl",
    "benchmark_2_1-2_3.jsonl",
    "benchmark_3_1-3_2.jsonl",
    "benchmark_4_1-4_2.jsonl",
]


def load_benchmark():
    rows = []
    used_ids = set()
    for filename in BENCHMARK_FILES:
        path = BENCHMARK_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Не найден benchmark-файл: {path}")
        with path.open(encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Некорректный JSON: {filename}, строка {line_number}"
                    ) from exc
                required = {
                    "id", "question", "answerable", "expected_answer",
                    "relevant_chunk_ids"
                }
                missing = required - row.keys()
                if missing:
                    raise ValueError(
                        f"{filename}, строка {line_number}: нет полей {sorted(missing)}"
                    )
                if row["id"] in used_ids:
                    raise ValueError(f"Повторяется ID теста: {row['id']}")
                used_ids.add(row["id"])
                row["_benchmark_file"] = filename
                rows.append(row)
    if len(rows) != EXPECTED_TEST_COUNT:
        raise ValueError(
            f"Ожидалось {EXPECTED_TEST_COUNT} сценариев, загружено {len(rows)}"
        )
    return rows


def get_relevant_ids(row):
    ids = row.get("relevant_chunk_ids")
    if not isinstance(ids, list):
        return []
    return list(dict.fromkeys(str(value) for value in ids if value))


def calculate_retrieval_metrics(retrieved, relevant_ids):
    if not relevant_ids:
        return {
            "recall_at_k": None,
            "precision_at_k": None,
            "mrr_at_k": None,
            "hit_rate_at_k": None,
        }
    retrieved_ids = [
        str(item["chunk_id"]) for item in retrieved if item.get("chunk_id") is not None
    ][:TOP_K]
    return {
        "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, TOP_K),
        "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, TOP_K),
        "mrr_at_k": reciprocal_rank(retrieved_ids, relevant_ids),
        "hit_rate_at_k": hit_at_k(retrieved_ids, relevant_ids, TOP_K),
    }


def calculate_summary(results):
    successful = [item for item in results if item["error"] is None]
    answerable = [item for item in successful if item["answerable"] is True]
    unanswerable = [item for item in successful if item["answerable"] is False]
    retrieval_checked = [item for item in successful if item["relevant_chunk_ids"]]

    def average(name):
        values = [item["retrieval_metrics"][name] for item in retrieval_checked
                  if item["retrieval_metrics"][name] is not None]
        return sum(values) / len(values) if values else None

    status_by_category = {}
    for item in successful:
        category = item.get("category") or "без категории"
        status_by_category.setdefault(category, Counter())
        status_by_category[category][item["status"]] += 1

    return {
        "search_type": "hybrid_faiss_bm25_rrf",
        "total_tests": len(results),
        "successful_tests": len(successful),
        "errors": len(results) - len(successful),
        "answerable_tests": len(answerable),
        "answerable_status_answered": sum(x["status"] == "answered" for x in answerable),
        "unanswerable_tests": len(unanswerable),
        "unanswerable_status_insufficient_context": sum(
            x["status"] == "insufficient_context" for x in unanswerable
        ),
        "status_counts_are_heuristic_not_expert_generation_metrics": True,
        "top_k": TOP_K,
        "retrieval_checked": len(retrieval_checked),
        "retrieval_recall_at_k": average("recall_at_k"),
        "retrieval_precision_at_k": average("precision_at_k"),
        "retrieval_mrr_at_k": average("mrr_at_k"),
        "retrieval_hit_rate_at_k": average("hit_rate_at_k"),
        "status_by_category": {
            category: dict(counts) for category, counts in status_by_category.items()
        },
    }


def save_results(results):
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = RESULTS_PATH.with_suffix('.jsonl.tmp')
    with temp_path.open('w', encoding='utf-8') as file:
        for item in results:
            file.write(json.dumps(item, ensure_ascii=False) + '\n')
    temp_path.replace(RESULTS_PATH)



def main():
    print("Проверяем подключение к Ollama...")
    check_ollama()
    benchmark = load_benchmark()
    print(f"Загружено сценариев: {len(benchmark)}")
    print("Инициализируем гибридный поиск FAISS + BM25...")
    model, index, chunks, lexical_index = initialize_hybrid()

    results = []
    for number, row in enumerate(benchmark, start=1):
        question = row["question"]
        relevant_ids = get_relevant_ids(row)
        retrieved = []
        answer = raw_answer = None
        sources = []
        status = "error"
        error_message = None
        print(f"[{number}/{len(benchmark)}] {row['id']}: {question}")
        try:
            retrieved = hybrid_search(
                question, model, index, chunks, lexical_index, top_k=TOP_K
            )
            generated = generate_answer(question, retrieved)
            answer = generated.get("answer")
            raw_answer = generated.get("raw_answer", answer)
            sources = generated.get("sources", [])
            status = generated.get("status", "unknown")
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            print("ОШИБКА:", error_message)

        metrics = calculate_retrieval_metrics(retrieved, relevant_ids)
        results.append({
            "id": row["id"],
            "benchmark_file": row["_benchmark_file"],
            "category": row.get("category"),
            "question": question,
            "answerable": row["answerable"],
            "expected_answer": row["expected_answer"],
            "expected_source": row.get("source"),
            "relevant_chunk_ids": relevant_ids,
            "answer": answer,
            "raw_answer": raw_answer,
            "status": status,
            "sources": sources,
            "retrieval_metrics": metrics,
            "retrieved_chunks": [
                {
                    "chunk_id": item.get("chunk_id"),
                    "title": item.get("title"),
                    "score": item.get("score"),
                    "bm25_score": item.get("bm25_score"),
                    "rrf_score": item.get("rrf_score"),
                    "text": item.get("text"),
                    "source": item.get("source"),
                }
                for item in retrieved
            ],
            "error": error_message,
        })
        save_results(results)
        print("Статус:", status)
        print("Найденные ID:", [item.get("chunk_id") for item in retrieved])

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as file:
        for item in results:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = calculate_summary(results)
    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\nИТОГИ ГИБРИДНОГО BENCHMARK")
    for key in (
        "total_tests", "successful_tests", "errors", "answerable_tests",
        "answerable_status_answered", "unanswerable_tests",
        "unanswerable_status_insufficient_context", "retrieval_checked",
        "retrieval_recall_at_k", "retrieval_precision_at_k",
        "retrieval_mrr_at_k", "retrieval_hit_rate_at_k",
    ):
        print(f"{key}: {summary[key]}")
    print("Результаты:", RESULTS_PATH)
    print("Сводка:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
