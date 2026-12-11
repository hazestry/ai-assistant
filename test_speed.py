import time
from retrieval import initialize_retrieval, search

# Измеряем время инициализации поискового модуля
start = time.perf_counter()

model, index, chunks = initialize_retrieval()

init_time = time.perf_counter() - start

print(f"Время инициализации: {init_time:.4f} сек.")

# Пробные вопросы для проверки скорости поиска
questions = [
    "Как получить материальную помощь?",
    "Где находится отдел практик?",
    "Как узнать расписание занятий?",
    "Сколько платят за рождение ребёнка?",
    "Где находится общежитие?",
    "Как получить повышенную стипендию?",
    "Где заказать справку об обучении?",
    "Куда обращаться по вопросам трудоустройства?",
    "Как восстановить доступ к образовательному порталу?",
    "Как приготовить борщ?"
]

# Прогрев модели перед измерениями
search(questions[0], model, index, chunks)

# Список для хранения времени поиска
times = []

# Измеряем время обработки каждого вопроса
for question in questions:

    start = time.perf_counter()

    results = search(question, model, index, chunks, top_k=5)

    elapsed = time.perf_counter() - start
    times.append(elapsed)

    print(f"\nВопрос: {question}")
    print(f"Время поиска: {elapsed:.4f} сек.")
    print("Найдено чанков:", len(results))

# Выводим итоговую статистику
print("\n--- Результаты тестирования ---")
print("Количество запросов:", len(questions))
print(f"Среднее время: {sum(times) / len(times):.4f} сек.")
print(f"Минимальное время: {min(times):.4f} сек.")
print(f"Максимальное время: {max(times):.4f} сек.")