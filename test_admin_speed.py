from time import perf_counter
from statistics import mean

from hybrid_search import initialize_hybrid, hybrid_search


# Контрольные запросы по административным подразделениям
QUESTIONS = [
    "Где находится деканат ИГО?",
    "Где находится дирекция ИСАиИ?",
    "Где находится дирекция ИММиМ?",
    "Где находится деканат ФФКиСМ?",
    "Где находится дирекция многопрофильного колледжа?",
    "Где находится деканат ИЭиАС?",
    "Кто директор ИЭиАС?",
    "Какой телефон дирекции ИГО?",
    "Какой адрес дирекции ИСАиИ?",
    "Какой график работы дирекции ИММиМ?"
]

# Количество повторений каждого запроса
REPEATS = 3


if __name__ == "__main__":

    # Инициализируем поисковый модуль
    model, index, chunks, lexical_index = initialize_hybrid()

    # Выполняем предварительный запрос для прогрева модели
    hybrid_search(
        QUESTIONS[0],
        model,
        index,
        chunks,
        lexical_index,
        top_k=5
    )

    all_times = []

    print("\n--- ПРОВЕРКА СКОРОСТИ RERANKING ---")

    for question in QUESTIONS:

        question_times = []

        # Повторяем каждый запрос три раза
        for _ in range(REPEATS):

            start = perf_counter()

            results = hybrid_search(
                question,
                model,
                index,
                chunks,
                lexical_index,
                top_k=5
            )

            elapsed = (perf_counter() - start) * 1000

            question_times.append(elapsed)
            all_times.append(elapsed)

        print(f"\nВопрос: {question}")
        print(f"Среднее время: {mean(question_times):.2f} мс")

    # Выводим итоговую статистику
    print("\n--- ИТОГОВЫЕ РЕЗУЛЬТАТЫ ---")
    print(f"Количество вопросов: {len(QUESTIONS)}")
    print(f"Количество измерений: {len(all_times)}")
    print(f"Среднее время: {mean(all_times):.2f} мс")
    print(f"Минимальное время: {min(all_times):.2f} мс")
    print(f"Максимальное время: {max(all_times):.2f} мс")