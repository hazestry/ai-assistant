from sentence_transformers import SentenceTransformer

# Название предобученной модели эмбеддингов
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# Загрузка модели для работы на CPU
def load_model():
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    return model


# Преобразование текстов в числовые векторы
def create_embeddings(model, texts):
    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )
    return embeddings


# Проверка работы модели
if __name__ == "__main__":

    model = load_model()

    # Пробные тексты по тематике университета
    texts = [
        "Государственная академическая стипендия",
        "Оформление производственной практики",
        "Получение материальной помощи",
        "Трудоустройство студентов и выпускников"
    ]

    # Получение эмбеддингов
    embeddings = create_embeddings(model, texts)

    # Вывод результатов векторизации
    print("Модель успешно загружена!")
    print("Количество текстов:", len(texts))
    print("Размерность вектора:", embeddings.shape[1])
    print("Размер матрицы:", embeddings.shape)

    # Первые 10 значений первого вектора
    print("Пример эмбеддинга:", embeddings[0][:10])