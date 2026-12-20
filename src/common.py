# -*- coding: utf-8 -*-
"""Общие функции проекта (этапы 0–2): загрузка, очистка, признаки, split и Pipeline.

Модуль используется ноутбуком ``notebooks/01_data_processing.ipynb``,
CLI-пайплайном ``src/run_data_processing.py`` и юнит-тестами
``tests/test_common.py``. Все преобразования, которые должны
обучаться по данным (imputer, scaler, one-hot encoder), вынесены в
``build_preprocessor`` / ``build_pipeline`` и применяются только к train.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Константы предметной области и эксперимента
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "flag_trip"
ID_COLUMN = "id_order"

DATETIME_COLUMNS = ["order_time", "offer_time", "assign_time", "arrive_time", "trip_time"]
DATETIME_FORMAT = "%d.%m.%Y,%H:%M:%S"

RAW_NUMERIC_COLUMNS = ["lat", "long"]
RAW_CATEGORICAL_COLUMNS = ["city"]

# Координаты центров городов (WGS84), используются только для расчёта
# расстояния от точки заказа до центра города.
CITY_CENTERS: dict[str, tuple[float, float]] = {
    "Москва": (55.7558, 37.6173),
    "Санкт-Петербург": (59.9343, 30.3351),
    "Казань": (55.7963, 49.1088),
    "Краснодар": (45.0355, 38.9753),
}

EARTH_RADIUS_KM = 6371.0
# Задержка offer_time - order_time более 24 часов считается аномальной:
# в данных это бимодальная группа из 781 записи (2–5 суток), которую
# сохраняем отдельным флагом, а не удаляем.
OFFER_DELAY_ANOMALY_MIN = 24.0 * 60.0

NUMERIC_FEATURES = [
    "lat",
    "long",
    "distance_to_center_km",
    "order_hour",
    "order_weekday",
    "is_weekend",
    "order_day",
    "offer_delay_min",
    "offer_delay_log",
    "offer_delay_anomaly",
]
CATEGORICAL_FEATURES = ["city"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Колонки, которые нельзя использовать как признаки из-за утечки целевой
# переменной или потому что они являются идентификаторами/сырыми метками времени.
LEAKAGE_COLUMNS = ["assign_time", "arrive_time", "trip_time", "flag_trip"]


# ---------------------------------------------------------------------------
# Загрузка и очистка (этап 0)
# ---------------------------------------------------------------------------
def resolve_data_path(root: str | Path | None = None) -> Path:
    """Найти ``taxi_data.csv``: env TAXI_DATA_PATH, data/, затем рядом с проектом."""
    root_path = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    env_path = os.environ.get("TAXI_DATA_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            root_path / "data" / "taxi_data.csv",
            root_path.parent / "taxi_data.csv",
            Path.cwd() / "data" / "taxi_data.csv",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Файл taxi_data.csv не найден. Положите его в data/taxi_data.csv "
        "(см. data/README.md) или укажите путь в переменной окружения TAXI_DATA_PATH."
    )


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Загрузить исходный CSV без изменений (для этапа 0)."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame, require_offer: bool = True) -> pd.DataFrame:
    """Очистить сырой датасет.

    Шаги:
    1. удалить полностью пустые строки (142 дубликата ``NaN``);
    2. удалить полные дубликаты;
    3. разобрать даты и время в ``datetime64``;
    4. удалить строки без целевой переменной ``flag_trip``;
    5. при ``require_offer=True`` оставить только заказы, по которым был
       получен оффер (``offer_time`` не пуст), — это популяция моделирования
       «состоится ли поездка после получения оффера».
    """
    work = df.copy()
    work = work.dropna(how="all")
    work = work.drop_duplicates()

    for col in DATETIME_COLUMNS:
        work[col] = pd.to_datetime(work[col], format=DATETIME_FORMAT, errors="coerce")

    work[TARGET] = pd.to_numeric(work[TARGET], errors="coerce")
    work = work.dropna(subset=[TARGET])
    work[TARGET] = work[TARGET].astype(int)

    if "id_order" in work.columns:
        work["id_order"] = pd.to_numeric(work["id_order"], errors="coerce").astype("Int64")

    if require_offer:
        work = work[work["offer_time"].notna() & work["order_time"].notna()].copy()

    return work.reset_index(drop=True)


def class_balance(y: Iterable[int]) -> dict[str, object]:
    """Доли классов и коэффициент дисбаланса (доля меньшинства / большинства)."""
    series = pd.Series(y).astype(int)
    counts = series.value_counts().sort_index()
    shares = counts / len(series)
    minority_share = float(shares.min())
    majority_share = float(shares.max())
    return {
        "counts": {int(k): int(v) for k, v in counts.items()},
        "shares": {int(k): float(v) for k, v in shares.items()},
        "imbalance_ratio": minority_share / majority_share,
    }


# ---------------------------------------------------------------------------
# Инженерия признаков (этап 1–2)
# ---------------------------------------------------------------------------
def haversine_km(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Расстояние по большому кругу между парами точек (широта/долгота), км."""
    lat1_r = np.radians(np.asarray(lat1, dtype=float))
    lon1_r = np.radians(np.asarray(lon1, dtype=float))
    lat2_r = np.radians(np.asarray(lat2, dtype=float))
    lon2_r = np.radians(np.asarray(lon2, dtype=float))

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить производные признаки к очищенному датафрейму.

    Используются только сведения, известные к моменту получения оффера:
    время заказа, город и координаты точки заказа, задержка до оффера.
    Пост-офферные метки времени (assign/arrive/trip) в признаки не входят.
    """
    out = df.copy()
    order_time = out["order_time"]

    out["order_hour"] = order_time.dt.hour.astype("int64")
    out["order_weekday"] = order_time.dt.dayofweek.astype("int64")
    out["is_weekend"] = (out["order_weekday"] >= 5).astype("int64")
    out["order_day"] = order_time.dt.day.astype("int64")

    offer_delay = (out["offer_time"] - out["order_time"]).dt.total_seconds() / 60.0
    out["offer_delay_min"] = offer_delay.clip(lower=0.0)
    out["offer_delay_log"] = np.log1p(out["offer_delay_min"])
    out["offer_delay_anomaly"] = (
        out["offer_delay_min"] > OFFER_DELAY_ANOMALY_MIN
    ).astype("int64")

    centers = out["city"].map(CITY_CENTERS)
    center_lat = centers.map(lambda v: v[0] if isinstance(v, tuple) else np.nan).astype(float)
    center_lon = centers.map(lambda v: v[1] if isinstance(v, tuple) else np.nan).astype(float)
    out["distance_to_center_km"] = haversine_km(
        out["lat"], out["long"], center_lat, center_lon
    )

    return out


# ---------------------------------------------------------------------------
# Разбиение и предобработка без утечек (этап 2)
# ---------------------------------------------------------------------------
def get_feature_lists() -> tuple[list[str], list[str]]:
    """Вернуть копии списков числовых и категориальных признаков."""
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Стратифицированное разбиение X/y на train/test ДО предобработки."""
    numeric, categorical = get_feature_lists()
    feature_columns = numeric + categorical
    missing = [c for c in feature_columns + [TARGET] if c not in df.columns]
    if missing:
        raise KeyError(f"В датафрейме отсутствуют колонки: {missing}")

    X = df[feature_columns].copy()
    y = df[TARGET].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_preprocessor(
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
) -> ColumnTransformer:
    """Собрать preprocessing ColumnTransformer, обучаемый только на train.

    Числовые признаки: медианная импутация + StandardScaler (масштаб не
    критичен для деревьев, но нужен для линейных моделей в Voting/Stacking).
    Категориальные: импутация модой + OneHotEncoder(handle_unknown="ignore").
    """
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES
    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    model,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
) -> Pipeline:
    """Обернуть предобработку и модель в единый sklearn Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(numeric_features, categorical_features),
            ),
            ("model", model),
        ]
    )


if __name__ == "__main__":
    import sys

    print(
        "src/common.py — библиотека общих функций этапов 0–2. "
        "Передаю запуск в src/run_data_processing.py...\n"
    )
    if __package__:
        from .run_data_processing import main as run_cli
    else:
        from run_data_processing import main as run_cli

    raise SystemExit(run_cli(sys.argv[1:]))
