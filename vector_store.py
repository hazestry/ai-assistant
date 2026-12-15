import faiss
import numpy as np
import hashlib
from pathlib import Path
from embeddings import load_model, create_embeddings
from data_loader import load_chunks, prepare_texts, CHUNKS_PATH

# Пути к индексу и контрольной сумме базы знаний
INDEX_PATH = Path(__file__).resolve().parent / "data" / "vector_index" / "index.faiss"
HASH_PATH = INDEX_PATH.parent / "chunks_hash.txt"


# Получение контрольной суммы базы знаний
def get_chunks_hash():
    return hashlib.sha256(CHUNKS_PATH.read_bytes()).hexdigest()


# Создание векторного индекса FAISS
def create_index(embeddings):
    embeddings = np.array(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


# Сохранение индекса и контрольной суммы
def save_index(index):
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Python открывает путь с Unicode на Windows; FAISS получает только байты.
    INDEX_PATH.write_bytes(faiss.serialize_index(index).tobytes())
    HASH_PATH.write_text(get_chunks_hash(), encoding="utf-8")


# Загрузка сохраненного индекса
def load_index():
    index_bytes = np.frombuffer(INDEX_PATH.read_bytes(), dtype=np.uint8)
    return faiss.deserialize_index(index_bytes)


# Проверка актуальности индекса
def is_index_valid():

    # Проверяем наличие необходимых файлов
    if not INDEX_PATH.exists() or not HASH_PATH.exists():
        return False

    # Сравниваем сохраненную и текущую контрольные суммы
    saved_hash = HASH_PATH.read_text(encoding="utf-8")

    return saved_hash == get_chunks_hash()


# Проверка работы модуля
if __name__ == "__main__":

    # Загружаем модель и базу знаний
    model = load_model()
    chunks = load_chunks()

    # Создаем эмбеддинги и индекс
    embeddings = create_embeddings(model, prepare_texts(chunks))
    index = create_index(embeddings)

    # Сохраняем индекс
    save_index(index)

    # Проверяем загрузку индекса
    loaded_index = load_index()

    print("Индекс успешно сохранен и загружен!")
    print("Размерность:", loaded_index.d)
    print("Количество векторов:", loaded_index.ntotal)
    print("Индекс актуален:", is_index_valid())