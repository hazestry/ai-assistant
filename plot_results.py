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

# Общие настройки оформления графиков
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


# Загрузка подробных результатов поиска
def load_jsonl(path):

    with path.open("r", encoding="utf-8-sig") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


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

# Шесть этапов развития поискового алгоритма
configurations = [
    (
        "retrieval_results_baseline",
        "Семантический",
        "#94A3B8"
    ),
    (
        "retrieval_results_normalized",
        "С нормализацией",
        "#60A5FA"
    ),
    (
        "retrieval_results_before_reranking",
        "Гибридный RRF",
        "#2563EB"
    ),
    (
        "retrieval_results_16_12",
        "Reranking 16.12",
        "#A78BFA"
    ),
    (
        "retrieval_results_17_12",
        "Reranking 17.12",
        "#7C3AED"
    ),
    (
        "retrieval_results_hybrid",
        "Reranking 19.12",
        "#0F766E"
    )
]

# Загружаем результаты всех шести конфигураций
summaries = [
    load_json(DATA_DIR / folder / "retrieval_summary.json")
    for folder, name, color in configurations
]

algorithms = [
    name for folder, name, color in configurations
]

colors = [
    color for folder, name, color in configurations
]

# Загружаем результаты исследования Top-K
top_k_results = [
    load_json(DATA_DIR / folder / "top_k_experiment.json")
    for folder, name, color in configurations
]

# Загружаем актуальные результаты исследования порогов
threshold_results = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "threshold_experiment.json"
)

# Загружаем актуальные результаты производительности
speed_results = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "speed_experiment.json"
)

# Загружаем подробные результаты поиска
retrieval_results = load_jsonl(
    DATA_DIR / "retrieval_results_hybrid"
    / "retrieval_results.jsonl"
)


# ==================================================
# ГРАФИК 1. Сравнение шести конфигураций поиска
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
width = 0.13

fig, ax = plt.subplots(figsize=(15, 8))

for i, summary in enumerate(summaries):

    # Переводим метрики в общую шкалу от 0 до 100
    values = [
        summary[metric] * 100
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - (len(summaries) - 1) / 2) * width,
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
    fontsize=16,
    fontweight="bold",
    pad=15
)

ax.set_ylabel("Значение метрики, шкала 0–100")
ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylim(0, 115)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot("01_algorithm_comparison.png")


# ==================================================
# ГРАФИК 2. Зависимость качества поиска от Top-K
# ==================================================

# Раздельные панели делают сравнение двух метрик читаемым.
fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True)

# Исходный алгоритм, RRF и две последние версии ранжирования.
selected_indices = [0, 2, 4, 5]

for ax, metric, metric_name in zip(
    axes, ["recall_at_k", "hit_rate_at_k"], ["Recall", "HitRate"]
):
    for i in selected_indices:

        rows = top_k_results[i]
        k_values = [row["top_k"] for row in rows]

        ax.plot(
            k_values,
            [row[metric] * 100 for row in rows],
            marker="o",
            linewidth=2.8 if i == 5 else 1.8,
            color=colors[i],
            label=algorithms[i]
        )

    # Отмечаем рекомендуемое число фрагментов.
    ax.axvline(
        5,
        color="#F59E0B",
        linestyle=":",
        label="Top-K = 5"
    )
    ax.set_title(metric_name, fontsize=14, fontweight="bold")
    ax.set_xlabel("Количество возвращаемых чанков")
    ax.set_xticks([1, 3, 5, 10])
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=9)

axes[0].set_ylabel("Значение метрики, %")
fig.suptitle("Влияние Top-K на качество поиска", fontsize=16, fontweight="bold")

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

# Новый рекомендуемый порог
ax.axvline(
    0.30,
    color="#16A34A",
    linestyle="--",
    label="Рекомендуемый порог = 0,30"
)

# Предыдущий рекомендуемый порог
ax.axvline(
    0.35,
    color="#DC2626",
    linestyle=":",
    label="Предыдущий порог = 0,35"
)

ax.set_title(
    "Влияние порога релевантности на итоговый поиск",
    fontsize=16,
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
# ГРАФИК 4. Успешные сценарии и пропуски
# ==================================================

# Рассчитываем количество сценариев,
# в которых найден хотя бы один эталонный чанк
successful = [
    round(
        summary["hit_rate_at_k"]
        * summary["evaluated_questions"]
    )
    for summary in summaries
]

# Рассчитываем количество пропусков
failed = [
    summary["evaluated_questions"] - success
    for summary, success in zip(summaries, successful)
]

x = np.arange(len(algorithms))

fig, ax = plt.subplots(figsize=(14, 7))

bars_success = ax.bar(
    x,
    successful,
    color="#16A34A",
    label="Найден релевантный чанк",
    width=0.58
)

bars_failed = ax.bar(
    x,
    failed,
    bottom=successful,
    color="#EF4444",
    label="Релевантный чанк не найден",
    width=0.58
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
    fontsize=16,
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

# Сохраняем фактические результаты отдельного
# контрольного эксперимента от 16.12.2026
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

for bars in [bars1, bars5]:

    ax.bar_label(
        bars,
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

ax.text(
    0.5,
    -0.15,
    "Контрольный эксперимент от 16.12.2026: 5 запросов",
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
# Последнее значение получено при административном
# тестировании от 19.12.2026: 30 измерений.
average_times = [
    speed_results["semantic_search"]["average_ms"],
    speed_results["hybrid_search"]["average_ms"],
    47.90
]

minimum_times = [
    speed_results["semantic_search"]["min_ms"],
    speed_results["hybrid_search"]["min_ms"],
    30.76
]

maximum_times = [
    speed_results["semantic_search"]["max_ms"],
    speed_results["hybrid_search"]["max_ms"],
    101.37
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
    "19.12.2026: общие запросы — по 10 измерений на алгоритм; "
    "административные — 30 измерений",
    transform=ax.transAxes,
    ha="center",
    fontsize=10,
    color="#64748B"
)

save_plot("06_search_performance.png")


# ==================================================
# ГРАФИК 7. Обоснование порога релевантности
# ==================================================

# Указываем три сценария benchmark, для которых
# проведена дополнительная диагностика.
# ID используются только для анализа результатов,
# а не для работы поискового алгоритма.
control_cases = [
    (
        "p2_13",
        "2_2_007",
        "Запись на пересдачу\np2_13"
    ),
    (
        "p4_19",
        "4_2_012",
        "Телефон общежития № 10\np4_19"
    ),
    (
        "p3_12",
        "3_1_1_007",
        "Задержка стипендии\np3_12"
    )
]

# Создаем словарь результатов по ID сценариев
results_by_id = {
    row["id"]: row
    for row in retrieval_results
}

case_names = []
case_scores = []

# Получаем фактические оценки семантического сходства
# непосредственно из сохраненных результатов.
for case_id, expected_chunk_id, name in control_cases:

    row = results_by_id[case_id]

    relevant_chunk = next(
        (
            chunk
            for chunk in row["retrieved_chunks"]
            if chunk["chunk_id"] == expected_chunk_id
        ),
        None
    )

    if relevant_chunk is None:

        raise ValueError(
            f"Чанк {expected_chunk_id} "
            f"не найден в сценарии {case_id}"
        )

    case_names.append(name)
    case_scores.append(relevant_chunk["score"])

# Отдельная ручная проверка от 19.12.2026, вне этого benchmark.
# Вопрос: «Как записаться на пересдачу через портал?».
# Найден чанк 2_2_007 на первом месте, но score ниже порога 0,30.
case_names.append("Короткий вопрос о\nпересдаче (ручной тест)")
case_scores.append(0.2274)

x = np.arange(len(case_names))

fig, ax = plt.subplots(figsize=(13, 7))

bars = ax.bar(
    x,
    case_scores,
    width=0.45,
    color=["#2563EB", "#2563EB", "#2563EB", "#F59E0B"],
    label="Семантическое сходство нужного чанка"
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=6,
    fontweight="bold",
    fontsize=13
)

# Рекомендуемый порог сохраняет три проверенных чанка benchmark
ax.axhline(
    0.30,
    color="#16A34A",
    linewidth=2,
    linestyle="--",
    label="Рекомендуемый порог — 0,30"
)

# При предыдущем пороге теряется инструкция
# по записи на пересдачу
ax.axhline(
    0.35,
    color="#DC2626",
    linewidth=2,
    linestyle="--",
    label="Предыдущий порог — 0,35"
)

ax.set_title(
    "Обоснование изменения порога релевантности",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_ylabel("Оценка семантического сходства")
ax.set_xticks(x)
ax.set_xticklabels(case_names)
ax.set_ylim(0, 0.8)
ax.legend(loc="upper center", fontsize=10)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.text(
    0.5,
    -0.15,
    "Порог 0,30 сохраняет три проверенных чанка benchmark;\n"
    "короткая формулировка о пересдаче выявляет ограничение фильтрации.",
    transform=ax.transAxes,
    ha="center",
    fontsize=11,
    color="#475569",
    fontweight="bold"
)

save_plot("07_threshold_validation.png")


print("\nВсе семь графиков успешно построены!")
print("Папка с графиками:", PLOTS_DIR)
