import faiss
import numpy as np
from embeddings import load_model, create_embeddings
from data_loader import load_chunks, prepare_texts


# Создание векторного индекса FAISS
def create_index(embeddings):

    # Преобразуем векторы в необходимый формат
    embeddings = np.array(embeddings, dtype="float32")

    # Определяем размерность векторов
    dimension = embeddings.shape[1]

    # Создаем индекс для поиска по скалярному произведению
    index = faiss.IndexFlatIP(dimension)

    # Добавляем все векторы в индекс
    index.add(embeddings)

    return index


# Проверка работы векторного хранилища
if __name__ == "__main__":

    # Загружаем модель и базу знаний
    model = load_model()
    chunks = load_chunks()
    texts = prepare_texts(chunks)

    # Преобразуем чанки в эмбеддинги
    embeddings = create_embeddings(model, texts)

    # Создаем индекс FAISS
    index = create_index(embeddings)

    print("Векторное хранилище успешно создано!")
    print("Размерность векторов:", index.d)
    print("Количество векторов:", index.ntotal)