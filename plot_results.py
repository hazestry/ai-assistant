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


# Загружаем результаты трех алгоритмов
baseline = load_json(
    DATA_DIR / "retrieval_results_baseline"
    / "retrieval_summary.json"
)

normalized = load_json(
    DATA_DIR / "retrieval_results_normalized"
    / "retrieval_summary.json"
)

hybrid = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "retrieval_summary.json"
)

# Загружаем результаты эксперимента с Top-K
baseline_top_k = load_json(
    DATA_DIR / "retrieval_results_baseline"
    / "top_k_experiment.json"
)

hybrid_top_k = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "top_k_experiment.json"
)

# Загружаем результаты эксперимента с порогами
threshold_results = load_json(
    DATA_DIR / "retrieval_results_hybrid"
    / "threshold_experiment.json"
)


# Названия исследуемых алгоритмов
algorithms = [
    "Семантический",
    "С нормализацией",
    "Гибридный"
]

summaries = [baseline, normalized, hybrid]

colors = ["#94A3B8", "#60A5FA", "#2563EB"]


# ==================================================
# ГРАФИК 1. Сравнение трех поисковых алгоритмов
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
width = 0.24

fig, ax = plt.subplots(figsize=(12, 6))

for i, summary in enumerate(summaries):

    # Переводим метрики в единую шкалу от 0 до 100
    values = [
        summary[metric] * 100
        for metric in metrics
    ]

    bars = ax.bar(
        x + (i - 1) * width,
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
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot("01_algorithm_comparison.png")


# ==================================================
# ГРАФИК 2. Зависимость качества поиска от Top-K
# ==================================================

fig, ax = plt.subplots(figsize=(11, 6))

# Значения Top-K
k_values = [
    row["top_k"] for row in hybrid_top_k
]

# Полнота исходного поиска
ax.plot(
    k_values,
    [row["recall_at_k"] * 100 for row in baseline_top_k],
    marker="o",
    linestyle="--",
    color="#94A3B8",
    label="Recall — исходный поиск"
)

# Полнота гибридного поиска
ax.plot(
    k_values,
    [row["recall_at_k"] * 100 for row in hybrid_top_k],
    marker="o",
    linewidth=2.5,
    color="#2563EB",
    label="Recall — гибридный поиск"
)

# HitRate исходного поиска
ax.plot(
    k_values,
    [row["hit_rate_at_k"] * 100 for row in baseline_top_k],
    marker="s",
    linestyle="--",
    color="#86EFAC",
    label="HitRate — исходный поиск"
)

# HitRate гибридного поиска
ax.plot(
    k_values,
    [row["hit_rate_at_k"] * 100 for row in hybrid_top_k],
    marker="s",
    linewidth=2.5,
    color="#16A34A",
    label="HitRate — гибридный поиск"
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
ax.legend()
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

fig, ax = plt.subplots(figsize=(11, 6))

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

# Отмечаем рекомендуемый порог
ax.axvline(
    0.35,
    color="#DC2626",
    linestyle="--",
    label="Рекомендуемый порог = 0,35"
)

ax.set_title(
    "Влияние порога релевантности на гибридный поиск",
    fontsize=15,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Порог семантического сходства")
ax.set_ylabel("Значение метрики, %")
ax.set_xticks(thresholds)
ax.set_ylim(0, 100)
ax.legend()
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

fig, ax = plt.subplots(figsize=(10, 6))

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
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_plot("04_successful_failed_queries.png")


print("\nВсе графики успешно построены!")
print("Папка с графиками:", PLOTS_DIR)