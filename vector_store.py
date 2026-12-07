import faiss
import numpy as np
from embeddings import load_model, create_embeddings


# Создание векторного хранилища
def create_index(embeddings):

    # Преобразуем векторы в формат float32 для FAISS
    embeddings = np.array(embeddings, dtype="float32")

    # Определяем размерность векторов
    dimension = embeddings.shape[1]

    # Создаем индекс для поиска по скалярному произведению
    index = faiss.IndexFlatIP(dimension)

    # Добавляем векторы в хранилище
    index.add(embeddings)

    return index


# Проверка работы векторного хранилища
if __name__ == "__main__":

    # Загружаем модель эмбеддингов
    model = load_model()

    # Пробные тексты по тематике университета
    texts = [
        "Государственная академическая стипендия",
        "Оформление производственной практики",
        "Получение материальной помощи",
        "Трудоустройство студентов и выпускников"
    ]

    # Преобразуем тексты в векторы
    embeddings = create_embeddings(model, texts)

    # Создаем векторное хранилище
    index = create_index(embeddings)

    # Проверяем результат
    print("Векторное хранилище успешно создано!")
    print("Размерность векторов:", index.d)
    print("Количество векторов в хранилище:", index.ntotal)