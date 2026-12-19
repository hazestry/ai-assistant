
from data_loader import load_chunks
from embeddings import load_model
from vector_store import load_index
from retrieval import search
from generation import generate_answer
from llm import check_ollama


def main():
    check_ollama()

    print("Загружаем базу знаний...")
    chunks = load_chunks()

    print("Загружаем модель эмбеддингов...")
    model = load_model()

    print("Загружаем FAISS...")
    index = load_index()

    while True:
        question = input(
            "\nВопрос (exit для выхода): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        retrieved = search(
            query=question,
            model=model,
            index=index,
            chunks=chunks,
            top_k=5
        )

        print("\nНайденные фрагменты:")

        for chunk in retrieved:
            print(
                chunk.get("chunk_id"),
                chunk.get("score"),
                chunk.get("title")
            )

        result = generate_answer(
            question,
            retrieved
        )

        print("\nОтвет:")
        print(result["answer"])

        print("\nСтатус:", result["status"])


if __name__ == "__main__":
    main()
