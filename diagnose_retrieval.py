import json

from hybrid_search import initialize_hybrid, hybrid_search
from retrieval import search
from lexical_search import lexical_search

print("Инициализация...")
model, index, chunks, lexical_index = initialize_hybrid()

tests = [
    ("p1_01", "Кто директор ИЭиАС?"),
    ("p1_02", "Где находится дирекция ИГО?"),
    ("p2_01", "Как посмотреть расписание пар своей группы без входа на портал?")
]

benchmark = {}

for filename in [
    "benchmark_1_1-1_3.jsonl",
    "benchmark_2_1-2_3.jsonl"
]:
    with open("data/benchmark/" + filename, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                benchmark[row["id"]] = row

for test_id, question in tests:

    print("\n" + "=" * 75)
    print("ВОПРОС:", question)

    expected = benchmark[test_id]["relevant_chunk_ids"]
    print("ЭТАЛОННЫЕ ID:", expected)

    semantic = search(question, model, index, chunks, top_k=10)
    lexical = lexical_search(question, lexical_index, chunks, top_k=10)
    hybrid = hybrid_search(
        question, model, index, chunks, lexical_index, top_k=10
    )

    for name, results in [
        ("FAISS", semantic),
        ("BM25", lexical),
        ("HYBRID + RERANK", hybrid)
    ]:
        ids = [item["chunk_id"] for item in results]

        print("\n", name)
        print("Найдено:", ids)
        print("Совпадения с эталоном:", [
            cid for cid in ids if cid in expected
        ])

print("\nДиагностика завершена.")
