import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Пути к папкам проекта
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = DATA_DIR / "plots"

# Создаем папку для сохранения графиков
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Общие настройки оформления
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False
})


# Загрузка результатов экспериментов
def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# Сохранение графика в высоком разрешении
def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()

    print("Сохранен график:", filename)


# ==================================================
# ЗАГРУЗКА РЕЗУЛЬТАТОВ ЭКСПЕРИМЕНТОВ
# ==================================================

# Исходный семантический поиск
baseline = load_json(
    DATA_DIR / "retrieval_results_baseline"
    / "retrieval_summary.json"
)

# Семантический поиск с нормализацией
normalized = load_json(
    DATA_DIR / "retrieval_results_normalized"
    / "retrieval_summary.json"
)

# Гибридный поиск до дополнительного ранжирования
hybrid = load_json(
    DATA_DIR / "retrieval_results_before_reranking"
    / "retrieval_summary.json"
)

# Обновленный гибридный поиск с Reranking
reranking = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "retrieval_summary.json"
)

# Результаты экспериментов с Top-K
baseline_top_k = load_json(
    DATA_DIR / "retrieval_results_baseline"
    / "top_k_experiment.json"
)

hybrid_top_k = load_json(
    DATA_DIR / "retrieval_results_before_reranking"
    / "top_k_experiment.json"
)

reranking_top_k = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "top_k_experiment.json"
)

# Результаты эксперимента с порогами
threshold_results = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "threshold_experiment.json"
)

# Результаты тестирования производительности
speed_results = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "speed_experiment.json"
)


# Названия четырех конфигураций поиска
algorithms = [
    "Семантический",
    "С нормализацией",
    "Гибридный RRF",
    "RRF + Reranking"
]

summaries = [
    baseline,
    normalized,
    hybrid,
    reranking
]

colors = [
    "#94A3B8",
    "#60A5FA",
    "#2563EB",
    "#7C3AED"
]


# ==================================================
# ГРАФИК 1. Сравнение четырех конфигураций поиска
# ==================================================

metrics = [
    "recall_at_k",
    "precision_at_k",
    "mrr_at_k",
    "hit_rate_at_k"
]

metric_names = [
    "Recall@5",
    "Precision@5",
    "MRR@5",
    "HitRate@5"
]

x = np.arange(len(metrics))
width = 0.19

fig, ax = plt.subplots(figsize=(13, 7))

for i, summary in enumerate(summaries):

    # Переводим метрики в единую шкалу от 0 до 100
    values = [
        summary[metric] * 100
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=algorithms[i],
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=9
    )

ax.set_title(
    "Сравнение качества поисковых алгоритмов",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_ylabel("Значение метрики, шкала 0–100")
ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylim(0, 110)
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot("01_algorithm_comparison.png")


# ==================================================
# ГРАФИК 2. Зависимость качества поиска от Top-K
# ==================================================

fig, ax = plt.subplots(figsize=(12, 7))

# Конфигурации для сравнения
top_k_configurations = [
    (
        baseline_top_k,
        "Семантический",
        "#94A3B8"
    ),
    (
        hybrid_top_k,
        "Гибридный RRF",
        "#2563EB"
    ),
    (
        reranking_top_k,
        "RRF + Reranking",
        "#7C3AED"
    )
]

for rows, name, color in top_k_configurations:

    k_values = [
        row["top_k"] for row in rows
    ]

    # Полнота поиска
    ax.plot(
        k_values,
        [row["recall_at_k"] * 100 for row in rows],
        marker="o",
        linewidth=2.2,
        linestyle="--",
        color=color,
        label=f"Recall — {name}"
    )

    # Доля успешных запросов
    ax.plot(
        k_values,
        [row["hit_rate_at_k"] * 100 for row in rows],
        marker="s",
        linewidth=2.5,
        color=color,
        label=f"HitRate — {name}"
    )

# Отмечаем рекомендуемое значение Top-K
ax.axvline(
    5,
    color="#F59E0B",
    linestyle=":",
    label="Рекомендуемый Top-K = 5"
)

ax.set_title(
    "Влияние Top-K на качество поиска",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Количество возвращаемых чанков")
ax.set_ylabel("Значение метрики, %")
ax.set_xticks(k_values)
ax.set_ylim(0, 100)
ax.legend(loc="lower right", fontsize=9)
ax.grid(alpha=0.2)

save_plot("02_top_k_comparison.png")


# ==================================================
# ГРАФИК 3. Влияние порога релевантности
# ==================================================

# Исключаем конфигурацию без порога
threshold_rows = [
    row for row in threshold_results
    if row["threshold"] is not None
]

thresholds = [
    row["threshold"] for row in threshold_rows
]

fig, ax = plt.subplots(figsize=(12, 7))

ax.plot(
    thresholds,
    [row["recall_at_k"] * 100 for row in threshold_rows],
    marker="o",
    linewidth=2.5,
    color="#2563EB",
    label="Recall"
)

ax.plot(
    thresholds,
    [row["context_precision"] * 100 for row in threshold_rows],
    marker="s",
    linewidth=2.5,
    color="#F59E0B",
    label="Точность контекста"
)

ax.plot(
    thresholds,
    [row["hit_rate_at_k"] * 100 for row in threshold_rows],
    marker="^",
    linewidth=2.5,
    color="#16A34A",
    label="HitRate"
)

# Отмечаем альтернативный порог
ax.axvline(
    0.30,
    color="#64748B",
    linestyle=":",
    label="Альтернативный порог = 0,30"
)

# Отмечаем текущий рабочий порог
ax.axvline(
    0.35,
    color="#DC2626",
    linestyle="--",
    label="Рабочий порог = 0,35"
)

ax.set_title(
    "Влияние порога релевантности после Reranking",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Порог семантического сходства")
ax.set_ylabel("Значение метрики, %")
ax.set_xticks(thresholds)
ax.set_ylim(0, 100)
ax.legend(fontsize=10)
ax.grid(alpha=0.2)

save_plot("03_relevance_threshold.png")


# ==================================================
# ГРАФИК 4. Успешные и неудачные сценарии
# ==================================================

# Рассчитываем количество успешных сценариев
successful = [
    round(
        summary["hit_rate_at_k"]
        * summary["evaluated_questions"]
    )
    for summary in summaries
]

# Рассчитываем количество сценариев без попаданий
failed = [
    summary["evaluated_questions"] - success
    for summary, success in zip(summaries, successful)
]

x = np.arange(len(algorithms))

fig, ax = plt.subplots(figsize=(12, 7))

bars_success = ax.bar(
    x,
    successful,
    color="#16A34A",
    label="Найден релевантный чанк",
    width=0.55
)

bars_failed = ax.bar(
    x,
    failed,
    bottom=successful,
    color="#EF4444",
    label="Релевантный чанк не найден",
    width=0.55
)

ax.bar_label(
    bars_success,
    label_type="center",
    color="white",
    fontweight="bold",
    fontsize=13
)

ax.bar_label(
    bars_failed,
    label_type="center",
    color="white",
    fontweight="bold",
    fontsize=13
)

ax.set_title(
    "Результативность поисковых алгоритмов",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_ylabel("Количество сценариев")
ax.set_xticks(x)
ax.set_xticklabels(algorithms)
ax.set_ylim(0, 110)
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot("04_successful_failed_queries.png")


# ==================================================
# ГРАФИК 5. Контрольное тестирование подразделений
# ==================================================

# Фактические результаты ручного тестирования
# пяти запросов от 16.12.2026
control_algorithms = [
    "Исходный\nгибридный поиск",
    "Расширенная\nнормализация",
    "Нормализация\n+ Reranking"
]

hit_rate_1 = [40, 20, 100]
hit_rate_5 = [60, 80, 100]

x = np.arange(len(control_algorithms))
width = 0.32

fig, ax = plt.subplots(figsize=(11, 7))

bars1 = ax.bar(
    x - width / 2,
    hit_rate_1,
    width,
    color="#2563EB",
    label="HitRate@1"
)

bars5 = ax.bar(
    x + width / 2,
    hit_rate_5,
    width,
    color="#7C3AED",
    label="HitRate@5"
)

ax.bar_label(
    bars1,
    fmt="%.0f%%",
    padding=4,
    fontweight="bold"
)

ax.bar_label(
    bars5,
    fmt="%.0f%%",
    padding=4,
    fontweight="bold"
)

ax.set_title(
    "Улучшение поиска по подразделениям университета",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_ylabel("Доля успешных запросов, %")
ax.set_xticks(x)
ax.set_xticklabels(control_algorithms)
ax.set_ylim(0, 120)
ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

# Указываем размер контрольной выборки
ax.text(
    0.5,
    -0.15,
    "Контрольная выборка: 5 запросов с известными адресами",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color="#64748B"
)

save_plot("05_department_search_comparison.png")


# ==================================================
# ГРАФИК 6. Производительность поискового модуля
# ==================================================

speed_algorithms = [
    "Семантический\nпоиск",
    "Гибридный\nпоиск",
    "Административные\nзапросы"
]

# Первые два значения загружаются из JSON.
# Последнее получено при отдельном тестировании
# административных запросов: 30 измерений.
average_times = [
    speed_results["semantic_search"]["average_ms"],
    speed_results["hybrid_search"]["average_ms"],
    47.19
]

minimum_times = [
    speed_results["semantic_search"]["min_ms"],
    speed_results["hybrid_search"]["min_ms"],
    31.00
]

maximum_times = [
    speed_results["semantic_search"]["max_ms"],
    speed_results["hybrid_search"]["max_ms"],
    91.07
]

x = np.arange(len(speed_algorithms))
width = 0.23

fig, ax = plt.subplots(figsize=(12, 7))

bars_min = ax.bar(
    x - width,
    minimum_times,
    width,
    label="Минимальное время",
    color="#93C5FD"
)

bars_avg = ax.bar(
    x,
    average_times,
    width,
    label="Среднее время",
    color="#2563EB"
)

bars_max = ax.bar(
    x + width,
    maximum_times,
    width,
    label="Максимальное время",
    color="#7C3AED"
)

for bars in [bars_min, bars_avg, bars_max]:

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
        fontsize=10
    )

ax.set_title(
    "Производительность поискового модуля на CPU",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_ylabel("Время выполнения запроса, мс")
ax.set_xticks(x)
ax.set_xticklabels(speed_algorithms)
ax.set_ylim(0, max(maximum_times) * 1.25)
ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.text(
    0.5,
    -0.15,
    "Общие запросы: 10 измерений; "
    "административные запросы: 30 измерений",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color="#64748B"
)

save_plot("06_search_performance.png")


print("\nВсе шесть графиков успешно построены!")
print("Папка с графиками:", PLOTS_DIR)