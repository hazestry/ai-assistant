import json
from pathlib import Path
from data_loader import load_chunks, BASE_DIR

# Папка с тестовыми сценариями
BENCHMARK_DIR = BASE_DIR / "data" / "benchmark"

# Обязательные поля тестового сценария
REQUIRED_FIELDS = {
    "id",
    "category",
    "question",
    "answerable",
    "expected_answer",
    "source",
    "relevant_fragment",
    "relevant_chunk_ids"
}


# Проверка одного файла benchmark
def validate_file(file_path, chunk_ids, question_ids):

    errors = []
    count = 0

    with file_path.open("r", encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            # Проверяем формат JSONL
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"Строка {number}: ошибка JSON")
                continue

            if not isinstance(row, dict):
                errors.append(f"Строка {number}: неверный тип записи")
                continue

            count += 1

            # Проверяем наличие обязательных полей
            missing = REQUIRED_FIELDS - row.keys()

            if missing:
                errors.append(
                    f"Строка {number}: отсутствуют поля {missing}"
                )

            # Проверяем уникальность идентификатора вопроса
            question_id = row.get("id")

            if question_id in question_ids:
                errors.append(f"Повторяющийся ID: {question_id}")

            question_ids.add(question_id)

            # Проверяем идентификаторы релевантных чанков
            relevant_ids = row.get("relevant_chunk_ids", [])

            if not isinstance(relevant_ids, list):
                errors.append(f"{question_id}: ожидается список ID")
                continue

            for chunk_id in relevant_ids:
                if chunk_id not in chunk_ids:
                    errors.append(
                        f"{question_id}: чанк {chunk_id} не найден"
                    )

    return count, errors


# Проверка всех файлов команды
if __name__ == "__main__":

    chunks = load_chunks()

    # Получаем все существующие идентификаторы чанков
    chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    question_ids = set()
    total_questions = 0
    total_errors = 0

    # Исторические evaluation_results рядом со сценариями имеют другую схему.
    for file_path in sorted(BENCHMARK_DIR.glob("benchmark_*.jsonl")):

        count, errors = validate_file(
            file_path, chunk_ids, question_ids
        )

        total_questions += count
        total_errors += len(errors)

        print(f"\nФайл: {file_path.name}")
        print("Количество сценариев:", count)
        print("Количество ошибок:", len(errors))

        if errors:
            for error in errors:
                print("-", error)
        else:
            print("Проверка пройдена успешно!")

    print("\n--- Общие результаты ---")
    print("Количество чанков:", len(chunks))
    print("Количество сценариев:", total_questions)
    print("Количество ошибок:", total_errors)