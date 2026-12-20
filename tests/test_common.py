# -*- coding: utf-8 -*-
"""Юнит-тесты общего модуля обработки данных (этапы 0–2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET,
    add_features,
    build_pipeline,
    build_preprocessor,
    class_balance,
    clean_data,
    haversine_km,
    split_data,
)


@pytest.fixture()
def raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id_order": 1,
                "order_time": "19.05.2025,10:30:00",
                "offer_time": "19.05.2025,10:36:00",
                "assign_time": "19.05.2025,10:37:00",
                "arrive_time": "19.05.2025,10:50:00",
                "trip_time": "19.05.2025,12:00:00",
                "flag_trip": 1.0,
                "city": "Москва",
                "lat": 55.7558,
                "long": 37.6173,
            },
            {
                "id_order": 2,
                "order_time": "19.05.2025,10:00:00",
                "offer_time": "21.05.2025,11:00:00",
                "assign_time": "21.05.2025,11:01:00",
                "arrive_time": np.nan,
                "trip_time": np.nan,
                "flag_trip": 0.0,
                "city": "Санкт-Петербург",
                "lat": 59.9343,
                "long": 30.3351,
            },
            {
                "id_order": 3,
                "order_time": "20.05.2025,08:00:00",
                "offer_time": np.nan,
                "assign_time": np.nan,
                "arrive_time": np.nan,
                "trip_time": np.nan,
                "flag_trip": 0.0,
                "city": "Казань",
                "lat": 55.7963,
                "long": 49.1088,
            },
            {col: np.nan for col in [
                "id_order", "order_time", "offer_time", "assign_time", "arrive_time",
                "trip_time", "flag_trip", "city", "lat", "long",
            ]},
            {col: np.nan for col in [
                "id_order", "order_time", "offer_time", "assign_time", "arrive_time",
                "trip_time", "flag_trip", "city", "lat", "long",
            ]},
            {
                "id_order": 4,
                "order_time": "20.05.2025,09:00:00",
                "offer_time": "20.05.2025,09:05:00",
                "assign_time": np.nan,
                "arrive_time": np.nan,
                "trip_time": np.nan,
                "flag_trip": np.nan,
                "city": "Москва",
                "lat": 55.75,
                "long": 37.62,
            },
        ]
    )


@pytest.fixture()
def model_frame() -> pd.DataFrame:
    rows = []
    for idx in range(20):
        rows.append(
            {
                "lat": 55.7 + idx * 0.001,
                "long": 37.6 + idx * 0.001,
                "distance_to_center_km": float(idx + 1),
                "order_hour": idx % 24,
                "order_weekday": idx % 7,
                "is_weekend": int((idx % 7) >= 5),
                "order_day": 19 + (idx % 7),
                "offer_delay_min": float(1 + idx),
                "offer_delay_log": float(np.log1p(1 + idx)),
                "offer_delay_anomaly": 0,
                "city": ["Москва", "Казань", "Казань", "Москва"][idx % 4],
                "flag_trip": idx % 2,
            }
        )
    return pd.DataFrame(rows)


def test_clean_data_drops_empty_rows_and_filters_scope(raw_frame: pd.DataFrame) -> None:
    cleaned = clean_data(raw_frame, require_offer=True)
    assert len(cleaned) == 2
    assert list(cleaned["id_order"]) == [1, 2]
    assert str(cleaned["order_time"].dtype).startswith("datetime64")
    assert str(cleaned["offer_time"].dtype).startswith("datetime64")
    assert cleaned[TARGET].dtype.kind in "iu"
    assert set(cleaned[TARGET]) == {0, 1}

    without_scope = clean_data(raw_frame, require_offer=False)
    assert len(without_scope) == 3
    assert 3 in set(without_scope["id_order"].astype(int))


def test_add_features_values_and_no_post_offer_dependency(raw_frame: pd.DataFrame) -> None:
    cleaned = clean_data(raw_frame, require_offer=True)
    features = add_features(cleaned)

    first = features.iloc[0]
    assert first["order_hour"] == 10
    assert first["order_weekday"] == 0  # 19.05.2025 — понедельник
    assert first["is_weekend"] == 0
    assert first["order_day"] == 19
    assert first["offer_delay_min"] == pytest.approx(6.0)
    assert first["offer_delay_log"] == pytest.approx(np.log1p(6.0))
    assert first["offer_delay_anomaly"] == 0
    assert first["distance_to_center_km"] == pytest.approx(0.0, abs=0.05)

    second = features.iloc[1]
    assert second["offer_delay_min"] == pytest.approx(2 * 24 * 60 + 60.0)
    assert second["offer_delay_anomaly"] == 1
    assert second["distance_to_center_km"] == pytest.approx(0.0, abs=0.05)

    # Пост-офферные метки не должны влиять на признаки.
    changed = cleaned.copy()
    changed["assign_time"] = pd.NaT
    changed["arrive_time"] = pd.NaT
    changed["trip_time"] = pd.NaT
    changed_features = add_features(changed)
    pd.testing.assert_frame_equal(
        features[FEATURE_COLUMNS + [TARGET]],
        changed_features[FEATURE_COLUMNS + [TARGET]],
    )


def test_haversine_and_class_balance() -> None:
    distance = haversine_km(
        np.array([55.7558]),
        np.array([37.6173]),
        np.array([59.9343]),
        np.array([30.3351]),
    )[0]
    assert distance == pytest.approx(635.0, abs=10.0)
    zero = haversine_km(np.array([55.0]), np.array([37.0]), np.array([55.0]), np.array([37.0]))
    assert zero[0] == pytest.approx(0.0)

    balance = class_balance(pd.Series([0, 0, 0, 1]))
    assert balance["counts"] == {0: 3, 1: 1}
    assert balance["shares"][1] == pytest.approx(0.25)
    assert balance["imbalance_ratio"] == pytest.approx(1 / 3)


def test_split_is_stratified_and_disjoint(model_frame: pd.DataFrame) -> None:
    X_train, X_test, y_train, y_test = split_data(model_frame, test_size=0.2, random_state=42)
    assert len(X_train) == 16 and len(X_test) == 4
    assert len(y_train) == 16 and len(y_test) == 4
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert y_train.sum() == 8 and y_test.sum() == 2
    assert set(y_train) == {0, 1} and set(y_test) == {0, 1}

    # Один и тот же random_state даёт одинаковое разбиение.
    X_train2, X_test2, _, _ = split_data(model_frame, test_size=0.2, random_state=42)
    pd.testing.assert_frame_equal(X_train, X_train2)
    pd.testing.assert_frame_equal(X_test, X_test2)

    # Строки train и test не пересекаются по уникальному lat.
    assert set(X_train["lat"]).isdisjoint(set(X_test["lat"]))


def test_preprocessor_and_pipeline_handle_train_only_unknown_and_nan(
    model_frame: pd.DataFrame,
) -> None:
    X_train, X_test, y_train, _ = split_data(model_frame, test_size=0.2, random_state=42)
    X_test = X_test.copy()
    X_test.iloc[0, X_test.columns.get_loc("city")] = "Неизвестный город"
    X_test.iloc[0, X_test.columns.get_loc("lat")] = np.nan

    preprocessor = build_preprocessor()
    train_matrix = preprocessor.fit_transform(X_train)
    test_matrix = preprocessor.transform(X_test)

    assert train_matrix.shape == (16, len(FEATURE_COLUMNS) - 1 + 2)  # 2 города в train
    assert test_matrix.shape == (4, train_matrix.shape[1])
    assert np.isfinite(train_matrix).all()
    assert np.isfinite(test_matrix).all()
    names = list(preprocessor.get_feature_names_out())
    assert "lat" in names and "order_hour" in names
    assert any(name.startswith("city_") for name in names)

    pipeline = build_pipeline(DummyClassifier(strategy="most_frequent"))
    assert isinstance(pipeline, Pipeline)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    assert predictions.shape == (4,)
    assert set(predictions).issubset({0, 1})
