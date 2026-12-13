import json
import generation

path = "data/benchmark/evaluation_results.jsonl"

with open(path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

test_ids = [
    "p1_19",
    "p1_20",
    "p1_21",
    "p1_23",
    "p3_15",
    "p3_25",
    "p4_01",
    "p4_05",
    "p4_06"
]

for test_id in test_ids:
    row = next(r for r in rows if r["id"] == test_id)

    print("\n" + "=" * 70)
    print("ТЕСТ:", test_id)
    print("ВОПРОС:", row["question"])
    print("ОЖИДАЕМОЕ ПОВЕДЕНИЕ:", row["expected_answer"])

    chunks = row["retrieved_chunks"]

    print("\nНАЙДЕННЫЕ ФРАГМЕНТЫ:")
    for i, chunk in enumerate(chunks, start=1):
        print(f"\nФрагмент {i}")
        print("ID:", chunk.get("chunk_id"))
        print("Оценка:", chunk.get("score"))
        print("Текст:", chunk.get("text"))

    print("\nОТВЕТ МОДЕЛИ:")

    result = generation.generate_answer(
        row["question"],
        chunks
    )

    print(result)