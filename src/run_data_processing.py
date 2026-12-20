# -*- coding: utf-8 -*-
"""CLI-пайплайн этапов 0–2 (Data Engineer) вне Jupyter.

Повторяет `notebooks/01_data_processing.ipynb` без ноутбука и строит те же
артефакты:

1. этап 0 — загрузка `taxi_data.csv`, пропуски, очистка, отбор заказов с
   оффером, баланс классов;
2. этап 1 — производные признаки, EDA-таблицы и 4 графика в `figures/`;
3. этап 2 — стратифицированный split до предобработки, `ColumnTransformer`
   (обучение только на train) и технический smoke-test `Pipeline`.

Результаты сохраняются в `results/` (JSON-сводка и CSV-таблицы). Папки
`data/`, `figures/` и `results/` не коммитятся (см. `.gitignore`).

Примеры запуска:
    python src/run_data_processing.py
    python src/run_data_processing.py --data ../taxi_data.csv --skip-figures
    python src/run_data_processing.py --results-dir results --figures-dir figures
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

try:  # запуск как модуль: python -m src.run_data_processing
    from .common import (  # type: ignore
        CATEGORICAL_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        RANDOM_STATE,
        TARGET,
        TEST_SIZE,
        add_features,
        build_pipeline,
        build_preprocessor,
        class_balance,
        clean_data,
        get_feature_lists,
        load_raw_data,
        resolve_data_path,
        split_data,
    )
except ImportError:  # запуск как скрипта: python src/run_data_processing.py
    from common import (  # type: ignore
        CATEGORICAL_FEATURES,
        FEATURE_COLUMNS,
        NUMERIC_FEATURES,
        RANDOM_STATE,
        TARGET,
        TEST_SIZE,
        add_features,
        build_pipeline,
        build_preprocessor,
        class_balance,
        clean_data,
        get_feature_lists,
        load_raw_data,
        resolve_data_path,
        split_data,
    )

ROOT = Path(__file__).resolve().parents[1]

TARGET_COLORS = {0: "#D95F02", 1: "#1B9E77"}
FIGURE_NAMES = [
    "01_target_distribution.png",
    "02_numeric_distributions.png",
    "03_city_counts.png",
    "04_target_relationships.png",
]

DELAY_BINS = [-np.inf, 5, 10, 15, np.inf]
DELAY_LABELS = ["0–5", "5–10", "10–15", ">15 (аномалия >24 ч)"]
DISTANCE_QUARTILE_LABELS = ["Q1 (ближе)", "Q2", "Q3", "Q4 (дальше)"]


# ---------------------------------------------------------------------------
# Вспомогательные преобразования для JSON/CSV/консоли
# ---------------------------------------------------------------------------
def _records(frame: pd.DataFrame, decimals: int = 6) -> list[dict[str, Any]]:
    """Преобразовать DataFrame в список словарей с native-типами для JSON."""
    result: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        item: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, (np.integer,)):
                item[str(key)] = int(value)
            elif isinstance(value, (np.floating, float)):
                item[str(key)] = round(float(value), decimals)
            elif isinstance(value, (np.bool_,)):
                item[str(key)] = bool(value)
            elif pd.isna(value):
                item[str(key)] = None
            else:
                item[str(key)] = value
        result.append(item)
    return result


def _display_path(path: Path, root: Path) -> str:
    """Короткий путь для вывода и сводки (без абсолютного пути пользователя)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()
        except ValueError:
            return path.name


def _fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", " ")


# ---------------------------------------------------------------------------
# Этап 0. Загрузка и очистка
# ---------------------------------------------------------------------------
def stage0_load_and_clean(data_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Загрузить сырой CSV, очистить данные и посчитать статистику этапа 0."""
    df_raw = load_raw_data(data_path)

    n_empty = int(df_raw.isna().all(axis=1).sum())
    n_dups = int(df_raw.duplicated().sum())
    n_dups_non_empty = int(df_raw.dropna(how="all").duplicated().sum())
    rows_missing_target = int(df_raw[TARGET].isna().sum()) if TARGET in df_raw.columns else 0

    clean_all = clean_data(df_raw, require_offer=False)
    df = clean_data(df_raw, require_offer=True)
    no_offer = clean_all[clean_all["offer_time"].isna()]

    missing_after = df.isna().sum()
    missing_after = missing_after[missing_after > 0]
    bal = class_balance(df[TARGET])

    summary: dict[str, Any] = {
        "raw_shape": [int(df_raw.shape[0]), int(df_raw.shape[1])],
        "raw_columns": [str(c) for c in df_raw.columns],
        "raw_missing": {str(k): int(v) for k, v in df_raw.isna().sum().items()},
        "empty_rows": n_empty,
        "duplicates_raw": n_dups,
        "duplicates_non_empty": n_dups_non_empty,
        "rows_missing_target": rows_missing_target,
        "rows_after_empty_drop": int(len(clean_all)),
        "excluded_no_offer": int(len(clean_all) - len(df)),
        "no_offer_target_rate": float(no_offer[TARGET].mean()) if len(no_offer) else None,
        "clean_shape": [int(df.shape[0]), int(df.shape[1])],
        "missing_after_clean": {str(k): int(v) for k, v in missing_after.items()},
        "class_balance": {
            "counts": {int(k): int(v) for k, v in bal["counts"].items()},
            "shares": {int(k): float(v) for k, v in bal["shares"].items()},
            "imbalance_ratio": round(float(bal["imbalance_ratio"]), 6),
        },
    }
    return df, summary


# ---------------------------------------------------------------------------
# Этап 1. Производные признаки и EDA
# ---------------------------------------------------------------------------
def stage1_add_features_and_eda(
    df: pd.DataFrame,
    raw_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    """Добавить производные признаки и собрать EDA-таблицы и сводку."""
    df = add_features(df)
    engineered_features = [c for c in df.columns if c not in raw_columns]

    overall_rate = float(df[TARGET].mean())
    total_orders = len(df)

    city_stats = (
        df.groupby("city")[TARGET]
        .agg(orders="count", target_rate="mean")
        .sort_values("target_rate", ascending=False)
        .reset_index()
    )
    city_stats["orders_share_pct"] = (city_stats["orders"] / total_orders * 100).round(2)
    city_stats["target_rate"] = city_stats["target_rate"].round(6)
    city_stats["target_rate_pct"] = (city_stats["target_rate"] * 100).round(2)

    hour_stats = (
        df.groupby("order_hour")[TARGET]
        .agg(orders="count", target_rate="mean")
        .reset_index()
    )
    hour_stats["target_rate"] = hour_stats["target_rate"].round(6)
    hour_stats["target_rate_pct"] = (hour_stats["target_rate"] * 100).round(2)

    work = df.copy()
    work["delay_group"] = pd.cut(
        work["offer_delay_min"],
        bins=DELAY_BINS,
        labels=DELAY_LABELS,
    )
    delay_stats = (
        work.groupby("delay_group", observed=True)[TARGET]
        .agg(orders="count", target_rate="mean")
        .reset_index()
    )
    delay_stats["delay_group"] = delay_stats["delay_group"].astype(str)
    delay_stats["target_rate"] = delay_stats["target_rate"].round(6)
    delay_stats["target_rate_pct"] = (delay_stats["target_rate"] * 100).round(2)

    work["distance_quartile"] = pd.qcut(
        work["distance_to_center_km"],
        q=4,
        labels=DISTANCE_QUARTILE_LABELS,
    )
    dist_stats = (
        work.groupby("distance_quartile", observed=True)[TARGET]
        .agg(orders="count", target_rate="mean")
        .reset_index()
    )
    dist_stats["distance_quartile"] = dist_stats["distance_quartile"].astype(str)
    dist_stats["target_rate"] = dist_stats["target_rate"].round(6)
    dist_stats["target_rate_pct"] = (dist_stats["target_rate"] * 100).round(2)

    weekend_stats = (
        df.groupby("is_weekend")[TARGET]
        .agg(orders="count", target_rate="mean")
        .reset_index()
    )
    weekend_stats["target_rate"] = weekend_stats["target_rate"].round(6)
    weekend_stats["target_rate_pct"] = (weekend_stats["target_rate"] * 100).round(2)

    peak = hour_stats.loc[hour_stats["target_rate"].idxmax()]
    low = hour_stats.loc[hour_stats["target_rate"].idxmin()]

    anomaly_mask = df["offer_delay_anomaly"] == 1
    anomaly_delays = df.loc[anomaly_mask, "offer_delay_min"]
    anomaly_summary: dict[str, Any] = {
        "count": int(anomaly_mask.sum()),
        "share_pct": round(float(anomaly_mask.mean() * 100), 2),
        "target_rate": (
            round(float(df.loc[anomaly_mask, TARGET].mean()), 6)
            if anomaly_mask.any()
            else None
        ),
        "target_rate_pct": (
            round(float(df.loc[anomaly_mask, TARGET].mean() * 100), 2)
            if anomaly_mask.any()
            else None
        ),
        "delay_min_minutes": round(float(anomaly_delays.min()), 2) if len(anomaly_delays) else None,
        "delay_max_minutes": round(float(anomaly_delays.max()), 2) if len(anomaly_delays) else None,
        "delay_min_days": round(float(anomaly_delays.min() / 1440), 2) if len(anomaly_delays) else None,
        "delay_max_days": round(float(anomaly_delays.max() / 1440), 2) if len(anomaly_delays) else None,
    }

    summary: dict[str, Any] = {
        "engineered_features": [str(c) for c in engineered_features],
        "orders_total": int(total_orders),
        "overall_target_rate": round(overall_rate, 6),
        "overall_target_rate_pct": round(overall_rate * 100, 2),
        "city": _records(city_stats),
        "delay_group": _records(delay_stats),
        "distance_quartile": _records(dist_stats),
        "hour": _records(hour_stats),
        "hour_peak": {
            "hour": int(peak["order_hour"]),
            "orders": int(peak["orders"]),
            "target_rate": round(float(peak["target_rate"]), 6),
            "target_rate_pct": round(float(peak["target_rate_pct"]), 2),
        },
        "hour_low": {
            "hour": int(low["order_hour"]),
            "orders": int(low["orders"]),
            "target_rate": round(float(low["target_rate"]), 6),
            "target_rate_pct": round(float(low["target_rate_pct"]), 2),
        },
        "weekend": _records(weekend_stats),
        "anomaly": anomaly_summary,
        "offer_delay_median_min": round(float(df["offer_delay_min"].median()), 2),
        "distance_median_km": round(float(df["distance_to_center_km"].median()), 2),
        "distance_max_km": round(float(df["distance_to_center_km"].max()), 2),
    }

    tables = {
        "city": city_stats,
        "delay": delay_stats,
        "distance": dist_stats,
        "weekend": weekend_stats,
    }
    return df, tables, summary


# ---------------------------------------------------------------------------
# Графики EDA (аналог ячеек ноутбука)
# ---------------------------------------------------------------------------
def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "font.size": 10,
            "axes.unicode_minus": False,
        }
    )


def build_figures(
    df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    figures_dir: Path,
) -> list[Path]:
    """Построить и сохранить 4 графика EDA в figures_dir."""
    _configure_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def save(fig: plt.Figure, filename: str) -> None:
        path = figures_dir / filename
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append(path)

    # 1. Целевая переменная
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    sns.countplot(
        data=df,
        x=TARGET,
        order=[0, 1],
        hue=TARGET,
        palette=TARGET_COLORS,
        legend=False,
        ax=ax,
    )
    total = len(df)
    for patch in ax.patches:
        height = patch.get_height()
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height + total * 0.012,
            f"{int(height)}\n({height / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0 — поездка не состоялась", "1 — поездка состоялась"])
    ax.set_xlabel("flag_trip")
    ax.set_ylabel("Количество заказов")
    ax.set_ylim(0, total * 0.62)
    ax.set_title("Распределение целевой переменной flag_trip")
    save(fig, FIGURE_NAMES[0])

    # 2. Числовые признаки: распределения и выбросы
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    sns.histplot(df["offer_delay_log"], bins=40, color="#4C72B0", ax=axes[0, 0])
    axes[0, 0].axvline(
        np.log1p(df["offer_delay_min"].median()),
        color="#D95F02",
        linestyle="--",
        linewidth=1.5,
    )
    axes[0, 0].set_title("Логарифм задержки до оффера")
    axes[0, 0].set_xlabel("log1p(offer_delay_min), мин")
    axes[0, 0].set_ylabel("Частота")

    sns.boxplot(x=df["offer_delay_min"], color="#4C72B0", log_scale=True, ax=axes[0, 1])
    axes[0, 1].set_title("Задержка до оффера (лог. шкала)")
    axes[0, 1].set_xlabel("offer_delay_min, мин")

    sns.histplot(df["distance_to_center_km"], bins=30, color="#55A868", ax=axes[0, 2])
    axes[0, 2].set_title("Расстояние до центра города")
    axes[0, 2].set_xlabel("distance_to_center_km, км")
    axes[0, 2].set_ylabel("Частота")

    sns.boxplot(x=df["distance_to_center_km"], color="#55A868", ax=axes[1, 0])
    axes[1, 0].set_title("Расстояние до центра: ящик с усами")
    axes[1, 0].set_xlabel("distance_to_center_km, км")

    sns.countplot(x="order_hour", data=df, color="#8172B3", ax=axes[1, 1])
    axes[1, 1].set_title("Распределение часа заказа")
    axes[1, 1].set_xlabel("order_hour")
    axes[1, 1].set_ylabel("Количество заказов")
    axes[1, 1].tick_params(axis="x", labelsize=8)

    sns.scatterplot(
        data=df,
        x="long",
        y="lat",
        hue="city",
        s=10,
        alpha=0.55,
        palette="tab10",
        ax=axes[1, 2],
    )
    axes[1, 2].set_title("Координаты точек заказа по городам")
    axes[1, 2].set_xlabel("long")
    axes[1, 2].set_ylabel("lat")
    axes[1, 2].legend(title=None, fontsize=8, loc="upper left")

    fig.suptitle("Числовые признаки: распределения и выбросы", fontsize=13, y=1.01)
    fig.tight_layout()
    save(fig, FIGURE_NAMES[1])

    # 3. Количество заказов по городам
    city_counts = df["city"].value_counts()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    sns.barplot(
        x=city_counts.index,
        y=city_counts.values,
        hue=city_counts.index,
        palette="Set2",
        legend=False,
        ax=ax,
    )
    for i, value in enumerate(city_counts.values):
        ax.text(
            i,
            value + len(df) * 0.008,
            f"{value}\n({value / len(df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Количество заказов по городам")
    ax.set_xlabel("")
    ax.set_ylabel("Количество заказов")
    ax.set_ylim(0, city_counts.max() * 1.22)
    save(fig, FIGURE_NAMES[2])

    # 4. Связь признаков с целевой переменной
    overall_rate = float(df[TARGET].mean())
    city_stats = tables["city"]
    delay_stats = tables["delay"]
    dist_stats = tables["distance"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    sns.barplot(
        data=city_stats,
        x="city",
        y="target_rate",
        hue="city",
        palette="Set2",
        order=city_stats["city"],
        legend=False,
        ax=ax,
    )
    for patch, (_, row) in zip(ax.patches, city_stats.iterrows()):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.012,
            f"{row['target_rate'] * 100:.1f}%\n(n={int(row['orders'])})",
            ha="center",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 0.8},
        )
    ax.axhline(
        overall_rate,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Среднее {overall_rate * 100:.1f}%",
    )
    ax.set_ylim(0, 0.72)
    ax.set_title("Доля поездок по городам")
    ax.set_xlabel("")
    ax.set_ylabel("Доля поездок (flag_trip = 1)")
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[0, 1]
    hour_stats = df.groupby("order_hour")[TARGET].agg(["count", "mean"]).reset_index()
    ax.plot(
        hour_stats["order_hour"],
        hour_stats["mean"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        color="#4C72B0",
    )
    ax.axhline(overall_rate, color="#555555", linestyle="--", linewidth=1.2)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(0.35, 0.65)
    ax.set_title("Доля поездок по часу заказа")
    ax.set_xlabel("Час заказа (order_hour)")
    ax.set_ylabel("Доля поездок (flag_trip = 1)")

    ax = axes[1, 0]
    sns.barplot(
        data=delay_stats,
        x="delay_group",
        y="target_rate",
        hue="delay_group",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    for patch, (_, row) in zip(ax.patches, delay_stats.iterrows()):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.012,
            f"{row['target_rate'] * 100:.1f}%\n(n={int(row['orders'])})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.axhline(overall_rate, color="#555555", linestyle="--", linewidth=1.2)
    ax.set_ylim(0, 0.70)
    ax.set_title("Доля поездок по задержке до оффера")
    ax.set_xlabel("Задержка offer_time − order_time")
    ax.set_ylabel("Доля поездок (flag_trip = 1)")

    ax = axes[1, 1]
    sns.barplot(
        data=dist_stats,
        x="distance_quartile",
        y="target_rate",
        hue="distance_quartile",
        palette="Blues",
        legend=False,
        ax=ax,
    )
    for patch, (_, row) in zip(ax.patches, dist_stats.iterrows()):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.012,
            f"{row['target_rate'] * 100:.1f}%\n(n={int(row['orders'])})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.axhline(overall_rate, color="#555555", linestyle="--", linewidth=1.2)
    ax.set_ylim(0, 0.70)
    ax.set_title("Доля поездок по расстоянию до центра")
    ax.set_xlabel("Квартиль distance_to_center_km")
    ax.set_ylabel("Доля поездок (flag_trip = 1)")

    fig.suptitle("Связь признаков с целевой переменной flag_trip", fontsize=13, y=1.01)
    fig.tight_layout()
    save(fig, FIGURE_NAMES[3])

    return saved


# ---------------------------------------------------------------------------
# Этап 2. Split и предобработка
# ---------------------------------------------------------------------------
def stage2_split_and_preprocess(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Стратифицированный split, fit препроцессора только на train, smoke-test."""
    X_train, X_test, y_train, y_test = split_data(
        df,
        test_size=test_size,
        random_state=random_state,
    )
    numeric_features, categorical_features = get_feature_lists()
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    train_array = np.asarray(X_train_prepared, dtype=float)
    test_array = np.asarray(X_test_prepared, dtype=float)
    nan_train = int(np.isnan(train_array).sum())
    nan_test = int(np.isnan(test_array).sum())

    # Технический smoke-test: проверяем, что Pipeline обучается и предсказывает.
    # Это не итоговая модель этапов 3–6, её метрики не считаются.
    smoke_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, random_state=random_state)
    )
    smoke_pipeline.fit(X_train, y_train)
    test_proba = smoke_pipeline.predict_proba(X_test)

    def split_row(name: str, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        return {
            "split": name,
            "rows": int(len(X)),
            "share": round(len(X) / len(df), 3),
            "class_0": int((y == 0).sum()),
            "class_1": int((y == 1).sum()),
            "target_rate_pct": round(float(y.mean() * 100), 2),
        }

    split_table = pd.DataFrame(
        [
            split_row("train", X_train, y_train),
            split_row("test", X_test, y_test),
        ]
    )

    summary: dict[str, Any] = {
        "test_size": float(test_size),
        "random_state": int(random_state),
        "numeric_features": list(numeric_features),
        "categorical_features": list(categorical_features),
        "feature_columns": list(numeric_features) + list(categorical_features),
        "split": {row["split"]: row for row in _records(split_table, decimals=4)},
        "preprocessed_train_shape": [int(v) for v in train_array.shape],
        "preprocessed_test_shape": [int(v) for v in test_array.shape],
        "preprocessed_feature_names": feature_names,
        "nan_train": nan_train,
        "nan_test": nan_test,
        "pipeline_steps": [name for name, _ in smoke_pipeline.steps],
        "smoke_test": {
            "model": f"LogisticRegression(max_iter=1000, random_state={random_state})",
            "proba_shape": [int(test_proba.shape[0]), int(test_proba.shape[1])],
            "first5_proba_class1": [round(float(v), 3) for v in test_proba[:5, 1]],
            "note": (
                "Техническая проверка сборки Pipeline; это не итоговая модель "
                "и не метрики этапов 3–6."
            ),
        },
    }
    tables = {"split": split_table}
    return summary, tables


# ---------------------------------------------------------------------------
# Консольный отчёт
# ---------------------------------------------------------------------------
def _print_report(
    summary: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    figure_paths: list[Path],
    summary_path: Path,
    root: Path,
) -> None:
    st0 = summary["stage0"]
    st1 = summary["stage1"]
    st2 = summary["stage2"]
    bal = st0["class_balance"]

    print("=== Этап 0. Загрузка и очистка ===")
    print("Файл данных:", summary["data_path"])
    print(f"Исходный файл: {st0['raw_shape'][0]} × {st0['raw_shape'][1]}")
    print(f"Полностью пустых строк: {st0['empty_rows']}")
    print(f"Полных дубликатов в исходнике: {st0['duplicates_raw']}")
    print(f"Строк с пропуском {TARGET}: {st0['rows_missing_target']}")
    print(f"Строк после удаления пустых/дублей: {st0['rows_after_empty_drop']}")
    no_offer_rate = st0["no_offer_target_rate"]
    no_offer_rate_text = f"{no_offer_rate:.3f}" if no_offer_rate is not None else "—"
    print(
        f"Исключено заказов без оффера: {_fmt_int(st0['excluded_no_offer'])} "
        f"(доля flag_trip=1 среди них: {no_offer_rate_text})"
    )
    print(f"Моделируемая выборка: {st0['clean_shape'][0]} × {st0['clean_shape'][1]}")
    if st0["missing_after_clean"]:
        missing_text = ", ".join(
            f"{col}={value}" for col, value in st0["missing_after_clean"].items()
        )
        print(f"Пропуски после очистки: {missing_text} (пост-офферные, не признаки)")
    else:
        print("Пропуски после очистки: нет")
    print(
        f"Класс 0: {bal['counts'][0]} ({bal['shares'][0] * 100:.2f}%); "
        f"класс 1: {bal['counts'][1]} ({bal['shares'][1] * 100:.2f}%)"
    )
    print(f"Коэффициент дисбаланса: {bal['imbalance_ratio']:.3f}")

    print("\n=== Этап 1. Производные признаки и EDA ===")
    print("Добавлены признаки:", ", ".join(st1["engineered_features"]))
    print("\nДоля поездок по городам:")
    print(tables["city"].to_string(index=False))
    print("\nДоля поездок по группам задержки до оффера:")
    print(tables["delay"].to_string(index=False))
    print("\nДоля поездок по квартилям расстояния до центра:")
    print(tables["distance"].to_string(index=False))
    print("\nВыходные vs будни:")
    print(tables["weekend"].to_string(index=False))
    peak = st1["hour_peak"]
    low = st1["hour_low"]
    print(
        f"\nМаксимум по часу: {peak['hour']:02d}:00 — "
        f"{peak['target_rate_pct']:.1f}% ({peak['orders']} заказов)"
    )
    print(
        f"Минимум по часу:  {low['hour']:02d}:00 — "
        f"{low['target_rate_pct']:.1f}% ({low['orders']} заказов)"
    )
    anomaly = st1["anomaly"]
    if anomaly["count"]:
        print(
            f"Аномальная задержка >24 ч: {anomaly['count']} ({anomaly['share_pct']:.2f}%), "
            f"доля поездок {anomaly['target_rate_pct']:.2f}%, "
            f"диапазон {anomaly['delay_min_days']:.2f}–{anomaly['delay_max_days']:.2f} сут."
        )
    if figure_paths:
        print("\nСохранены графики:")
        for path in figure_paths:
            print(" ", _display_path(path, root))

    print("\n=== Этап 2. Split и предобработка ===")
    print(f"Числовые признаки ({len(st2['numeric_features'])}): {', '.join(st2['numeric_features'])}")
    print(f"Категориальные признаки: {', '.join(st2['categorical_features'])}")
    print("\nРазбиение train/test:")
    print(tables["split"].to_string(index=False))
    print(
        f"После предобработки: train {tuple(st2['preprocessed_train_shape'])}, "
        f"test {tuple(st2['preprocessed_test_shape'])}"
    )
    print(f"NaN в матрицах: train={st2['nan_train']}, test={st2['nan_test']}")
    print(f"Признаки после предобработки ({len(st2['preprocessed_feature_names'])}): "
          f"{', '.join(st2['preprocessed_feature_names'])}")
    print(f"Шаги Pipeline: {st2['pipeline_steps']}")
    smoke = st2["smoke_test"]
    print(
        f"Smoke-test {smoke['model']}: predict_proba {tuple(smoke['proba_shape'])}, "
        f"первые 5 вероятностей класса 1: {smoke['first5_proba_class1']}"
    )
    print("\nСохранено:", _display_path(summary_path, root))
    print("Пайплайн этапов 0–2 выполнен успешно.")


# ---------------------------------------------------------------------------
# Основной запуск
# ---------------------------------------------------------------------------
def run_pipeline(
    data_path: str | Path | None = None,
    figures_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    *,
    build_plots: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    root: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Выполнить этапы 0–2 и сохранить артефакты; вернуть сводку."""
    root_path = Path(root).resolve() if root is not None else ROOT

    if data_path is None:
        resolved_data = resolve_data_path(root_path)
    else:
        resolved_data = Path(data_path).expanduser()
        if not resolved_data.is_absolute():
            resolved_data = (Path.cwd() / resolved_data).resolve()
        if not resolved_data.is_file():
            raise FileNotFoundError(f"Файл данных не найден: {resolved_data}")

    resolved_figures = (
        Path(figures_dir).expanduser().resolve()
        if figures_dir is not None
        else root_path / "figures"
    )
    resolved_results = (
        Path(results_dir).expanduser().resolve()
        if results_dir is not None
        else root_path / "results"
    )

    df_clean, st0 = stage0_load_and_clean(resolved_data)
    df, tables, st1 = stage1_add_features_and_eda(df_clean, st0["raw_columns"])

    saved_figures: list[Path] = []
    if build_plots:
        saved_figures = build_figures(df, tables, resolved_figures)

    st2, st2_tables = stage2_split_and_preprocess(
        df,
        test_size=test_size,
        random_state=random_state,
    )

    all_tables = {**tables, **st2_tables}
    resolved_results.mkdir(parents=True, exist_ok=True)

    bal = st0["class_balance"]
    balance_table = pd.DataFrame(
        [
            {
                "class": 0,
                "description": "Поездка не состоялась",
                "count": bal["counts"][0],
                "share_pct": round(bal["shares"][0] * 100, 2),
            },
            {
                "class": 1,
                "description": "Поездка состоялась",
                "count": bal["counts"][1],
                "share_pct": round(bal["shares"][1] * 100, 2),
            },
        ]
    )
    table_files = {
        "class_balance.csv": balance_table,
        "eda_city.csv": tables["city"],
        "eda_delay.csv": tables["delay"],
        "eda_distance.csv": tables["distance"],
        "eda_weekend.csv": tables["weekend"],
        "split_summary.csv": st2_tables["split"],
    }
    for filename, frame in table_files.items():
        frame.to_csv(resolved_results / filename, index=False)

    summary_path = resolved_results / "data_processing_summary.json"
    summary: dict[str, Any] = {
        "variant": "V2",
        "data_path": _display_path(resolved_data, root_path),
        "figures_dir": _display_path(resolved_figures, root_path),
        "results_dir": _display_path(resolved_results, root_path),
        "figures": [_display_path(path, root_path) for path in saved_figures],
        "tables": [_display_path(resolved_results / name, root_path) for name in table_files],
        "summary_file": _display_path(summary_path, root_path),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
        },
        "stage0": st0,
        "stage1": st1,
        "stage2": st2,
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    if verbose:
        _print_report(summary, all_tables, saved_figures, summary_path, root_path)

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Пайплайн этапов 0–2 ЛР № 6 (вариант 2): очистка taxi_data.csv, "
            "EDA, признаки, split и предобработка без ноутбука."
        )
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Путь к taxi_data.csv (по умолчанию ищется data/taxi_data.csv или ../taxi_data.csv).",
    )
    parser.add_argument(
        "--figures-dir",
        default=None,
        help="Куда сохранять графики EDA (по умолчанию figures/ в корне репозитория).",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Куда сохранять JSON-сводку и CSV-таблицы (по умолчанию results/).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Не строить графики (быстрый режим без matplotlib-вывода).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help=f"Доля test-выборки (по умолчанию {TEST_SIZE}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help=f"random_state разбиения и моделей (по умолчанию {RANDOM_STATE}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size должен быть в интервале (0, 1).")

    try:
        run_pipeline(
            data_path=args.data,
            figures_dir=args.figures_dir,
            results_dir=args.results_dir,
            build_plots=not args.skip_figures,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"Ошибка обработки данных: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
