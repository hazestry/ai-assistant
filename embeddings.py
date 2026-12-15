import numpy as np
from sentence_transformers import SentenceTransformer
from data_loader import load_chunks, prepare_texts

# Название и версия модели эмбеддингов
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

# Максимальная длина текста в токенах
MAX_TOKENS = 128


# Загрузка модели на CPU
def load_model():
    model = SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device="cpu"
    )
    model.max_seq_length = MAX_TOKENS
    return model


# Преобразование текстов в векторы
def create_embeddings(model, texts):

    # Проверяем длину текстов, чтобы избежать обрезания
    lengths = [
        len(model.tokenizer.encode(text, truncation=False))
        for text in texts
    ]

    if max(lengths) > MAX_TOKENS:
        raise ValueError("Превышена допустимая длина текста")

    # Создаем нормализованные векторы для FAISS
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return np.array(embeddings, dtype="float32")


# Проверка работы модуля
if __name__ == "__main__":

    # Загружаем модель и базу знаний
    model = load_model()
    chunks = load_chunks()
    texts = prepare_texts(chunks)

    # Векторизуем всю базу знаний
    embeddings = create_embeddings(model, texts)

    print("Векторизация успешно завершена!")
    print("Количество чанков:", len(chunks))
    print("Размер матрицы:", embeddings.shape)
    print("Тип данных:", embeddings.dtype)

    # Проверяем нормализацию векторов
    norms = np.linalg.norm(embeddings, axis=1)
    print("Векторы нормализованы:", np.allclose(norms, 1))