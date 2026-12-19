
from llm import check_ollama
from generation import generate_answer


def main():
    print("Проверка подключения к Ollama...")

    check_ollama()

    print("Ollama доступна.")
    print()

    question = input("Введите вопрос: ").strip()

    # Временный пример контекста.
    # Для реального теста замените его чанками из базы.
    test_chunks = [
        {
            "chunk_id": "test_001",
            "section": "Тестовый раздел",
            "title": "Тестовый материал",
            "text": (
                "Это тестовый материал. "
                "Он используется только для проверки "
                "работы генерации."
            ),
            "source": "Тестовый источник",
            "score": 0.9
        }
    ]

    result = generate_answer(
        question,
        test_chunks
    )

    print("\nОтвет:")
    print(result["answer"])

    print("\nСтатус:")
    print(result["status"])


if __name__ == "__main__":
    main()
