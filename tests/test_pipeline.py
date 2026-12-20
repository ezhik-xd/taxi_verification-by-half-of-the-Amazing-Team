# -*- coding: utf-8 -*-
"""Тесты CLI-пайплайна этапов 0–2 (src/run_data_processing.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common import CITY_CENTERS  # noqa: E402
from run_data_processing import FIGURE_NAMES, main, run_pipeline  # noqa: E402

RAW_COLUMNS = [
    "id_order",
    "order_time",
    "offer_time",
    "assign_time",
    "arrive_time",
    "trip_time",
    "flag_trip",
    "city",
    "lat",
    "long",
]

ENGINEERED_FEATURES = {
    "order_hour",
    "order_weekday",
    "is_weekend",
    "order_day",
    "offer_delay_min",
    "offer_delay_log",
    "offer_delay_anomaly",
    "distance_to_center_km",
}

TABLE_FILES = [
    "class_balance.csv",
    "eda_city.csv",
    "eda_delay.csv",
    "eda_distance.csv",
    "eda_weekend.csv",
    "split_summary.csv",
]


def _fmt(ts: pd.Timestamp) -> str:
    return ts.strftime("%d.%m.%Y,%H:%M:%S")


def _make_raw_csv(path: Path) -> Path:
    """Синтетический CSV со структурой taxi_data.csv (4 города, все группы)."""
    base = pd.Timestamp("2025-05-19 00:00:00")
    cities = list(CITY_CENTERS)
    rows: list[dict[str, object]] = []

    n_normal = 120
    n_anomaly = 20
    for i in range(n_normal + n_anomaly):
        city = cities[i % 4]
        center_lat, center_lon = CITY_CENTERS[city]
        # Уникальное смещение от центра, чтобы квартили расстояния не имели ties.
        offset = 0.003 + i * 0.0011 + (i % 7) * 0.002
        order_dt = base + pd.Timedelta(hours=i * 1.03)

        if i < n_normal:
            delay_min = 1 + (i % 14)  # 1–14 минут: группы 0–5, 5–10, 10–15
            flag = 1 if i % 2 == 0 else 0
        else:
            k = i - n_normal + 1
            delay_min = 2 * 1440 + k * (3 * 1440 / (n_anomaly + 1))  # 2–5 суток
            flag = 1 if i % 3 == 0 else 0

        offer_dt = order_dt + pd.Timedelta(minutes=float(delay_min))
        if flag == 1:
            assign_dt = offer_dt + pd.Timedelta(minutes=2)
            arrive_dt = assign_dt + pd.Timedelta(minutes=8)
            trip_dt = arrive_dt + pd.Timedelta(minutes=30)
        else:
            assign_dt = arrive_dt = trip_dt = None

        rows.append(
            {
                "id_order": 1000 + i,
                "order_time": _fmt(order_dt),
                "offer_time": _fmt(offer_dt),
                "assign_time": _fmt(assign_dt) if assign_dt is not None else np.nan,
                "arrive_time": _fmt(arrive_dt) if arrive_dt is not None else np.nan,
                "trip_time": _fmt(trip_dt) if trip_dt is not None else np.nan,
                "flag_trip": float(flag),
                "city": city,
                "lat": center_lat + offset * 0.75,
                "long": center_lon + offset,
            }
        )

    # 6 заказов без оффера (все flag_trip = 0) — должны быть исключены.
    for j in range(6):
        city = cities[j % 4]
        center_lat, center_lon = CITY_CENTERS[city]
        order_dt = base + pd.Timedelta(hours=10 + j)
        rows.append(
            {
                "id_order": 2000 + j,
                "order_time": _fmt(order_dt),
                "offer_time": np.nan,
                "assign_time": np.nan,
                "arrive_time": np.nan,
                "trip_time": np.nan,
                "flag_trip": 0.0,
                "city": city,
                "lat": center_lat + 0.01,
                "long": center_lon + 0.01,
            }
        )

    # 2 полностью пустые строки и 1 полный дубликат непустой строки.
    rows.extend([{col: np.nan for col in RAW_COLUMNS} for _ in range(2)])
    rows.append(dict(rows[0]))

    frame = pd.DataFrame(rows, columns=RAW_COLUMNS)
    frame.to_csv(path, index=False)
    return path


@pytest.fixture()
def synthetic_csv(tmp_path: Path) -> Path:
    return _make_raw_csv(tmp_path / "taxi_data.csv")


def test_run_pipeline_creates_artifacts_and_matches_stage_numbers(
    synthetic_csv: Path, tmp_path: Path
) -> None:
    figures_dir = tmp_path / "figures"
    results_dir = tmp_path / "results"

    summary = run_pipeline(
        data_path=synthetic_csv,
        figures_dir=figures_dir,
        results_dir=results_dir,
        root=tmp_path,
        verbose=False,
    )

    # Этап 0: 149 строк в исходнике, 2 пустые, 1 непустой дубликат, 6 без оффера.
    st0 = summary["stage0"]
    assert st0["raw_shape"] == [149, 10]
    assert st0["empty_rows"] == 2
    assert st0["duplicates_non_empty"] == 1
    assert st0["excluded_no_offer"] == 6
    assert st0["no_offer_target_rate"] == 0.0
    assert st0["clean_shape"] == [140, 10]
    assert st0["class_balance"]["counts"] == {0: 73, 1: 67}
    assert st0["class_balance"]["imbalance_ratio"] == pytest.approx(67 / 73, abs=1e-5)
    assert set(st0["missing_after_clean"]) == {"assign_time", "arrive_time", "trip_time"}

    # Этап 1: 8 производных признаков, 20 аномальных задержек > 24 ч.
    st1 = summary["stage1"]
    assert set(st1["engineered_features"]) == ENGINEERED_FEATURES
    assert st1["orders_total"] == 140
    assert st1["anomaly"]["count"] == 20
    assert st1["anomaly"]["share_pct"] == pytest.approx(20 / 140 * 100, abs=0.01)
    assert st1["anomaly"]["delay_min_days"] >= 2.0
    assert st1["anomaly"]["delay_max_days"] <= 5.0
    assert len(st1["city"]) == 4
    assert sum(row["orders"] for row in st1["delay_group"]) == 140
    assert sum(row["orders"] for row in st1["distance_quartile"]) == 140

    # Этап 2: стратифицированный split 112/28, 14 столбцов после OneHot, без NaN.
    st2 = summary["stage2"]
    assert st2["split"]["train"]["rows"] == 112
    assert st2["split"]["test"]["rows"] == 28
    assert st2["split"]["train"]["class_0"] + st2["split"]["train"]["class_1"] == 112
    assert st2["split"]["test"]["class_0"] + st2["split"]["test"]["class_1"] == 28
    assert st2["preprocessed_train_shape"] == [112, 14]
    assert st2["preprocessed_test_shape"] == [28, 14]
    assert st2["nan_train"] == 0 and st2["nan_test"] == 0
    assert st2["pipeline_steps"] == ["preprocessor", "model"]
    assert st2["smoke_test"]["proba_shape"] == [28, 2]
    assert len(st2["smoke_test"]["first5_proba_class1"]) == 5

    # Артефакты: 4 графика, 6 CSV и JSON-сводка.
    assert summary["figures"] == [f"figures/{name}" for name in FIGURE_NAMES]
    for name in FIGURE_NAMES:
        fig_path = figures_dir / name
        assert fig_path.is_file() and fig_path.stat().st_size > 1000
    for name in TABLE_FILES:
        csv_path = results_dir / name
        assert csv_path.is_file() and csv_path.stat().st_size > 0

    summary_path = results_dir / "data_processing_summary.json"
    assert summary_path.is_file()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["variant"] == "V2"
    assert saved["data_path"] == "taxi_data.csv"
    assert saved["stage0"]["clean_shape"] == [140, 10]
    assert saved["stage2"]["preprocessed_train_shape"] == [112, 14]
    assert saved["stage2"]["smoke_test"]["proba_shape"] == [28, 2]


def test_cli_main_skip_figures_and_custom_split(
    synthetic_csv: Path, tmp_path: Path
) -> None:
    figures_dir = tmp_path / "figs"
    results_dir = tmp_path / "res"

    exit_code = main(
        [
            "--data",
            str(synthetic_csv),
            "--figures-dir",
            str(figures_dir),
            "--results-dir",
            str(results_dir),
            "--skip-figures",
            "--test-size",
            "0.25",
            "--random-state",
            "7",
        ]
    )
    assert exit_code == 0
    assert not figures_dir.exists()

    saved = json.loads(
        (results_dir / "data_processing_summary.json").read_text(encoding="utf-8")
    )
    assert saved["figures"] == []
    assert saved["stage2"]["test_size"] == 0.25
    assert saved["stage2"]["random_state"] == 7
    assert saved["stage2"]["split"]["train"]["rows"] == 105
    assert saved["stage2"]["split"]["test"]["rows"] == 35
    assert saved["stage2"]["smoke_test"]["proba_shape"] == [35, 2]

    # Отсутствующий файл данных — понятная ошибка с кодом возврата 1.
    missing_code = main(["--data", str(tmp_path / "missing.csv")])
    assert missing_code == 1
