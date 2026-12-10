import faiss
import numpy as np
from pathlib import Path
from embeddings import load_model, create_embeddings
from data_loader import load_chunks, prepare_texts

# Путь для хранения индекса
INDEX_PATH = Path(__file__).resolve().parent / "data" / "vector_index" / "index.faiss"


# Создание векторного индекса
def create_index(embeddings):
    embeddings = np.array(embeddings, dtype="float32")
    dimension = embeddings.shape[1]

    # Поиск по скалярному произведению
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


# Сохранение индекса на диск
def save_index(index):

    # Создаем папку, если она отсутствует
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))


# Загрузка сохраненного индекса
def load_index():
    return faiss.read_index(str(INDEX_PATH))


# Проверка работы модуля
if __name__ == "__main__":

    model = load_model()
    chunks = load_chunks()
    texts = prepare_texts(chunks)

    # Векторизация и создание индекса
    embeddings = create_embeddings(model, texts)
    index = create_index(embeddings)

    # Сохранение индекса
    save_index(index)
    print("Индекс успешно сохранен!")

    # Проверка загрузки
    loaded_index = load_index()

    print("Индекс успешно загружен!")
    print("Размерность:", loaded_index.d)
    print("Количество векторов:", loaded_index.ntotal)
    print("Путь к индексу:", INDEX_PATH)