# -*- coding: utf-8 -*-
"""ML Engineer: этапы 3–4. Decision Tree и ансамбли.

Запуск:
    python src/run_ml_engineer.py
    python -m src.run_ml_engineer

Результаты сохраняются в results/ml_engineer_summary.json, таблицы в results/*.csv,
графики в figures/*.png и лучшая модель в models/best_model.joblib.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

try:  # запуск как модуль: python -m src.run_ml_engineer
    from .common import add_features, clean_data, load_raw_data, resolve_data_path, split_data
    from .experiments import run_decision_tree_experiment, run_ensemble_comparison
except ImportError:  # запуск как скрипта: python src/run_ml_engineer.py
    from common import add_features, clean_data, load_raw_data, resolve_data_path, split_data
    from experiments import run_decision_tree_experiment, run_ensemble_comparison


def main() -> int:
    """Запустить этапы 3–4 ML Engineer и сохранить результаты."""
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    figures_dir = root / "figures"
    models_dir = root / "models"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    # Загрузить данные
    print("Загрузка данных...")
    df = add_features(clean_data(load_raw_data(resolve_data_path(root))))
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}\n")

    summary = {
        "stage": "ML Engineer (этапы 3-4)",
        "data": {
            "X_train_shape": list(X_train.shape),
            "X_test_shape": list(X_test.shape),
            "y_train_shape": list(y_train.shape),
            "y_test_shape": list(y_test.shape),
        },
    }

    # Этап 3: Decision Tree
    print("=" * 70)
    print("ЭТАП 3: ДЕРЕВО РЕШЕНИЙ")
    print("=" * 70)
    tree_results = run_decision_tree_experiment(
        X_train, X_test, y_train, y_test,
        results_dir=results_dir,
        figures_dir=figures_dir,
    )

    print("\n1. Сравнение критериев gini vs entropy (depth=3):")
    print(tree_results["criterion_table"].to_string(index=False))

    print("\n2. Информационный выигрыш по признакам:")
    print(tree_results["feature_importance"].head(10).to_string(index=False))

    print("\n3. Анализ переобучения (ROC-AUC train vs test по глубине):")
    depth_analysis = (
        tree_results["depth_table"]
        .pivot(index="max_depth", columns="split", values="roc_auc")
        .reindex([1, 2, 3, 4, 5, 8, 12, "unbounded"])
        .rename(columns={"train": "train_roc_auc", "test": "test_roc_auc"})
        .reset_index()
    )
    depth_analysis["overfit_gap"] = (
        depth_analysis["train_roc_auc"] - depth_analysis["test_roc_auc"]
    )
    print(depth_analysis.to_string(index=False))

    summary["stage_3_decision_tree"] = {
        "criterion_comparison": tree_results["criterion_table"].to_dict("records"),
        "feature_importance": tree_results["feature_importance"].to_dict("records"),
        "depth_analysis": depth_analysis.to_dict("records"),
        "artifacts": [
            "05_decision_tree_depth3.png",
            "06_decision_tree_confusion_matrices.png",
            "07_decision_tree_depth_overfit.png",
            "decision_tree_criterion_comparison.csv",
            "decision_tree_feature_importance.csv",
            "decision_tree_depth_metrics.csv",
        ],
    }

    # Этап 4: Ансамбли
    print("\n" + "=" * 70)
    print("ЭТАП 4: АНСАМБЛЕВЫЕ МОДЕЛИ")
    print("=" * 70)
    ensemble_results = run_ensemble_comparison(
        X_train, X_test, y_train, y_test,
        results_dir=results_dir,
        figures_dir=figures_dir,
        cv_splits=5,
    )

    comparison = ensemble_results["comparison"][
        [
            "model",
            "cv_roc_auc",
            "cv_std",
            "cv_f1",
            "cv_recall",
            "oob_roc_auc",
            "test_roc_auc",
            "test_f1",
            "test_recall",
            "test_g_mean",
        ]
    ].copy()

    print("\nСравнение моделей по CV ROC-AUC:")
    print(comparison.to_string(index=False))

    print(f"\nЛучшая модель по CV ROC-AUC: {ensemble_results['best_model_name']}")

    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(ensemble_results["best_estimator"], best_model_path)

    ensemble_artifacts = [
        "08_model_comparison_confusion_matrices.png",
        "model_comparison.csv",
        "best_hyperparameters.json",
        *ensemble_results["cv_result_files"],
        "best_model.joblib",
    ]
    summary["stage_4_ensembles"] = {
        "comparison": comparison.to_dict("records"),
        "best_model": ensemble_results["best_model_name"],
        "best_model_path": "models/best_model.joblib",
        "artifacts": ensemble_artifacts,
    }

    # Сохранить отдельную сводку ML Engineer (не затираем data_processing_summary.json!)
    summary_path = results_dir / "ml_engineer_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРезультаты сохранены в {summary_path}")

    print("\n" + "=" * 70)
    print("ЗАВЕРШЕНО")
    print("=" * 70)
    print("\nСохранённые артефакты:")
    for artifact in [
        *summary["stage_3_decision_tree"]["artifacts"],
        *summary["stage_4_ensembles"]["artifacts"],
    ]:
        if artifact.endswith(".png"):
            artifact_path = figures_dir / artifact
        elif artifact.endswith(".joblib"):
            artifact_path = models_dir / artifact
        else:
            artifact_path = results_dir / artifact
        if artifact_path.exists():
            print(f"  - {artifact_path.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
