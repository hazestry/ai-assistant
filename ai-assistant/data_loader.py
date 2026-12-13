import json
from pathlib import Path

# Корневая папка проекта
BASE_DIR = Path(__file__).resolve().parent

# Пути к полной и пробной базам знаний
CHUNKS_PATH = BASE_DIR / "data" / "knowledge_base" / "chunks.jsonl"
SAMPLE_PATH = BASE_DIR / "data" / "knowledge_base" / "chunks_sample.jsonl"

# Обязательные поля каждого чанка
REQUIRED_FIELDS = {
    "chunk_id",
    "section",
    "title",
    "text",
    "source",
    "date"
}


# Загрузка чанков из файла JSONL
def load_chunks(file_path=CHUNKS_PATH):
    file_path = Path(file_path)
    chunks = []
    chunk_ids = set()

    # Проверяем существование файла
    if not file_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    # Читаем файл построчно
    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):

            # Пропускаем пустые строки
            if not line.strip():
                continue

            # Преобразуем строку JSON в словарь Python
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Ошибка JSON в строке {line_number}"
                ) from error

            # Проверяем тип записи
            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Строка {line_number}: ожидается объект JSON"
                )

            # Проверяем наличие обязательных полей
            missing_fields = REQUIRED_FIELDS - chunk.keys()

            if missing_fields:
                raise ValueError(
                    f"Строка {line_number}: отсутствуют поля "
                    f"{missing_fields}"
                )

            # Проверяем основные текстовые поля
            for field in REQUIRED_FIELDS - {"date"}:
                if not isinstance(chunk[field], str) or not chunk[field].strip():
                    raise ValueError(
                        f"Строка {line_number}: неверное поле {field}"
                    )

            # Дата может отсутствовать
            if chunk["date"] is not None and not isinstance(chunk["date"], str):
                raise ValueError(
                    f"Строка {line_number}: неверный формат даты"
                )

            # Проверяем уникальность идентификатора
            if chunk["chunk_id"] in chunk_ids:
                raise ValueError(
                    f"Повторяющийся ID: {chunk['chunk_id']}"
                )

            chunk_ids.add(chunk["chunk_id"])
            chunks.append(chunk)

    # Проверяем, что база не пустая
    if not chunks:
        raise ValueError("База знаний не содержит чанков")

    return chunks


# Подготовка текстов для модели эмбеддингов
def prepare_texts(chunks):

    # Объединяем заголовок и текст каждого чанка
    # Формат согласован с участницей № 2
    return [
        f"{chunk['title']}\n{chunk['text']}"
        for chunk in chunks
    ]


# Проверка работы загрузчика
if __name__ == "__main__":

    # Загружаем пробную и полную базы знаний
    sample_chunks = load_chunks(SAMPLE_PATH)
    chunks = load_chunks(CHUNKS_PATH)

    # Подготавливаем тексты для векторизации
    texts = prepare_texts(chunks)

    print("База знаний успешно загружена!")
    print("Количество пробных чанков:", len(sample_chunks))
    print("Количество всех чанков:", len(chunks))
    print("Количество уникальных ID:",
          len({chunk["chunk_id"] for chunk in chunks}))
    print("Количество подготовленных текстов:", len(texts))

    print("\nПример первого чанка:")
    print("ID:", chunks[0]["chunk_id"])
    print("Раздел:", chunks[0]["section"])
    print("Заголовок:", chunks[0]["title"])
    print("Текст:", chunks[0]["text"])
    print("Источник:", chunks[0]["source"])
    print("Дата:", chunks[0]["date"])