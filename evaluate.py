
import json
import re
from pathlib import Path
from collections import Counter

from data_loader import load_chunks
from embeddings import load_model
from vector_store import load_index
from retrieval import search
from generation import generate_answer
from llm import check_ollama


PROJECT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = PROJECT_DIR / "data" / "benchmark"
RESULTS_PATH = BENCHMARK_DIR / "evaluation_results.jsonl"
SUMMARY_PATH = BENCHMARK_DIR / "evaluation_summary.json"

TOP_K = 5


def normalize_text(text):
    """Нормализует текст для предварительного сравнения фрагментов."""
    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_benchmark():
    """Загружает тесты из всех JSONL-файлов benchmark."""
    rows = []

    for file in sorted(BENCHMARK_DIR.glob("*.jsonl")):
        if file.name == RESULTS_PATH.name:
            continue

        with file.open(encoding="utf-8-sig") as f:
            for number, line in enumerate(f, 1):
                if not line.strip():
                    continue

                try:
                    row = json.loads(line)
                    row["_benchmark_file"] = file.name
                    rows.append(row)
                except json.JSONDecodeError as error:
                    print(
                        f"Ошибка JSON: {file.name}, "
                        f"строка {number}: {error}"
                    )

    return rows


def check_retrieval(row, retrieved):
    """
    Проверяет, встретился ли ожидаемый фрагмент
    в найденных чанках.

    Это проверка текстового совпадения, а не
    полноценная семантическая оценка.
    """
    expected = []

    fragment = row.get("relevant_fragment")
    if fragment:
        expected.append(fragment)

    chunks = row.get("chunks", [])
    if isinstance(chunks, list):
        expected.extend(chunks)

    expected = [
        normalize_text(item)
        for item in expected
        if normalize_text(item)
    ]

    if not expected:
        return None

    for chunk in retrieved:
        text = normalize_text(chunk.get("text", ""))

        for item in expected:
            if item in text or text in item:
                return True

    return False


def main():
    print("Проверяем подключение к Ollama...")
    check_ollama()

    print("Загружаем benchmark...")
    benchmark = load_benchmark()

    if not benchmark:
        print("Тесты не найдены.")
        return

    print(f"Всего тестов: {len(benchmark)}")

    print("\nЗагружаем базу знаний...")
    chunks = load_chunks()

    print("Загружаем модель эмбеддингов...")
    model = load_model()

    print("Загружаем FAISS...")
    index = load_index()

    print("\nНачинаем тестирование...\n")

    results = []

    for number, row in enumerate(benchmark, start=1):
        question = row["question"]

        print(
            f"[{number}/{len(benchmark)}] "
            f"{row.get('id', 'без ID')}: {question}"
        )

        try:
            retrieved = search(
                query=question,
                model=model,
                index=index,
                chunks=chunks,
                top_k=TOP_K
            )

            result = generate_answer(question, retrieved)

            retrieval_hit = check_retrieval(row, retrieved)

            output = {
                "id": row.get("id"),
                "category": row.get("category"),
                "question": question,
                "answerable": row.get("answerable"),
                "expected_answer": row.get("expected_answer"),
                "answer": result["answer"],
                "status": result["status"],
                "sources": result.get("sources", []),
                "retrieval_hit": retrieval_hit,
                "retrieved_chunks": [
                    {
                        "chunk_id": chunk.get("chunk_id"),
                        "title": chunk.get("title"),
                        "score": chunk.get("score"),
                        "text": chunk.get("text")
                    }
                    for chunk in retrieved
                ],
                "error": None
            }

            print("Статус:", result["status"])
            print("Поиск:", retrieval_hit)

        except Exception as error:
            print("ОШИБКА:", error)

            output = {
                "id": row.get("id"),
                "category": row.get("category"),
                "question": question,
                "answerable": row.get("answerable"),
                "expected_answer": row.get("expected_answer"),
                "answer": None,
                "status": "error",
                "sources": [],
                "retrieval_hit": None,
                "retrieved_chunks": [],
                "error": str(error)
            }

        results.append(output)

    # Сохраняем результаты каждого теста.
    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    # Подсчитываем общие метрики.
    total = len(results)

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

    retrieval_checked = [
        row for row in successful
        if row["retrieval_hit"] is not None
    ]

    retrieval_hits = [
        row for row in retrieval_checked
        if row["retrieval_hit"] is True
    ]

    summary = {
        "total_tests": total,
        "successful_tests": len(successful),
        "errors": total - len(successful),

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

        "retrieval_checked": len(retrieval_checked),
        "retrieval_hits": len(retrieval_hits),

        "retrieval_hit_rate": (
            len(retrieval_hits) / len(retrieval_checked)
            if retrieval_checked else None
        ),

        "status_by_category": {},
    }

    category_status = {}

    for row in successful:
        category = row.get("category", "без категории")
        category_status.setdefault(category, Counter())
        category_status[category][row["status"]] += 1

    summary["status_by_category"] = {
        category: dict(counter)
        for category, counter in category_status.items()
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 45)
    print("ИТОГИ ТЕСТИРОВАНИЯ")
    print("=" * 45)

    print(f"Всего тестов: {total}")
    print(f"Успешно выполнено: {len(successful)}")
    print(f"Ошибок: {total - len(successful)}")

    print("\nВопросы с ответом в базе:")
    print(f"Всего: {len(answerable)}")
    print(
        "Модель ответила:",
        summary["answerable_answered"]
    )

    print("\nВопросы без достаточного ответа:")
    print(f"Всего: {len(unanswerable)}")
    print(
        "Модель отказала:",
        summary["unanswerable_refused"]
    )

    print("\nПоиск:")
    print(
        f"Совпадения: {len(retrieval_hits)} "
        f"из {len(retrieval_checked)}"
    )

    if summary["retrieval_hit_rate"] is not None:
        print(
            "Доля совпадений:",
            f"{summary['retrieval_hit_rate']:.1%}"
        )

    print("\nРезультаты сохранены:")
    print(RESULTS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
