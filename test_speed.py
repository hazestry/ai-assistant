import json
from time import perf_counter
from statistics import mean
from pathlib import Path

from retrieval import search
from hybrid_search import initialize_hybrid, hybrid_search


# Количество возвращаемых чанков
TOP_K = 5

# Папка для сохранения результатов
RESULTS_DIR = (
    Path(__file__).resolve().parent
    / "data"
    / "retrieval_results_hybrid"
)

# Тестовые пользовательские запросы
QUESTIONS = [
    "Где находится отдел практик?",
    "Какой размер академической стипендии?",
    "Где подать документы на ПГАС?",
    "Как получить материальную помощь?",
    "Как посмотреть расписание занятий?",
    "Как записаться на пересдачу?",
    "Где находится центр карьеры?",
    "Сколько стоит проживание в общежитии?",
    "Не пришла стипуха, кому писать?",
    "Как приготовить борщ?"
]


# Расчет статистики времени выполнения
def calculate_statistics(times):

    return {
        "average_ms": mean(times),
        "min_ms": min(times),
        "max_ms": max(times)
    }


# Основная функция тестирования
def test_speed():

    # Измеряем время инициализации системы
    start = perf_counter()

    model, index, chunks, lexical_index = initialize_hybrid()

    initialization_time = perf_counter() - start

    # Предварительный запуск для прогрева модели
    search(
        QUESTIONS[0],
        model,
        index,
        chunks,
        top_k=TOP_K
    )

    hybrid_search(
        QUESTIONS[0],
        model,
        index,
        chunks,
        lexical_index,
        top_k=TOP_K
    )

    semantic_times = []
    hybrid_times = []
    results = []

    for number, question in enumerate(QUESTIONS, start=1):

        # Измеряем время семантического поиска
        start = perf_counter()

        search(
            question,
            model,
            index,
            chunks,
            top_k=TOP_K
        )

        semantic_time = (perf_counter() - start) * 1000

        # Измеряем время гибридного поиска
        start = perf_counter()

        hybrid_search(
            question,
            model,
            index,
            chunks,
            lexical_index,
            top_k=TOP_K
        )

        hybrid_time = (perf_counter() - start) * 1000

        semantic_times.append(semantic_time)
        hybrid_times.append(hybrid_time)

        # Сохраняем результаты измерения
        results.append({
            "question": question,
            "semantic_ms": semantic_time,
            "hybrid_ms": hybrid_time
        })

        print(f"\n[{number}/{len(QUESTIONS)}] {question}")
        print(f"Семантический поиск: {semantic_time:.2f} мс")
        print(f"Гибридный поиск: {hybrid_time:.2f} мс")

    # Формируем итоговую статистику
    summary = {
        "total_questions": len(QUESTIONS),
        "total_chunks": len(chunks),
        "top_k": TOP_K,
        "initialization_seconds": initialization_time,
        "semantic_search": calculate_statistics(semantic_times),
        "hybrid_search": calculate_statistics(hybrid_times),
        "results": results
    }

    # Сохраняем результаты в JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "speed_experiment.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    # Выводим итоговую таблицу
    print("\n--- РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ ---")

    print("Количество вопросов:", len(QUESTIONS))
    print("Количество чанков:", len(chunks))
    print("Top-K:", TOP_K)

    print(
        f"Время инициализации: "
        f"{initialization_time:.4f} с"
    )

    print("\nСемантический поиск:")
    print(f"Среднее время: {mean(semantic_times):.2f} мс")
    print(f"Минимальное время: {min(semantic_times):.2f} мс")
    print(f"Максимальное время: {max(semantic_times):.2f} мс")

    print("\nГибридный поиск:")
    print(f"Среднее время: {mean(hybrid_times):.2f} мс")
    print(f"Минимальное время: {min(hybrid_times):.2f} мс")
    print(f"Максимальное время: {max(hybrid_times):.2f} мс")

    print("\nРезультаты сохранены:", output_path)


if __name__ == "__main__":
    test_speed()