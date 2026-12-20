# -*- coding: utf-8 -*-
"""ML Engineer: этапы 3–4. Decision Tree и ансамбли.

Запуск: python src/run_ml_engineer.py

Результаты сохраняются в results/data_processing_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import add_features, clean_data, load_raw_data, resolve_data_path, split_data
from experiments import run_decision_tree_experiment, run_ensemble_comparison


def main():
    """Запустить этапы 3–4 ML Engineer и сохранить результаты."""
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    figures_dir = root / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # Загрузить данные
    print("Загрузка данных...")
    df = add_features(clean_data(load_raw_data(resolve_data_path(root))))
    X_train, X_test, y_train, y_test = split_data(df)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}\n")

    summary = {
        "stage": "ML Engineer (этапы 3-4)",
        "data": {
            "X_train_shape": X_train.shape,
            "X_test_shape": X_test.shape,
            "y_train_shape": y_train.shape,
            "y_test_shape": y_test.shape,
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

    print("\n3. Анализ переобучения (ROC-AUC по глубине):")
    depth_analysis = tree_results["depth_table"].groupby("max_depth")[["roc_auc"]].mean().reset_index()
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

    # Этап 4-6: Ансамбли
    print("\n" + "=" * 70)
    print("ЭТАПЫ 4–6: АНСАМБЛЕВЫЕ МОДЕЛИ")
    print("=" * 70)
    ensemble_results = run_ensemble_comparison(
        X_train, X_test, y_train, y_test,
        results_dir=results_dir,
        figures_dir=figures_dir,
        cv_splits=5,
    )

    comparison = ensemble_results["comparison"][
        ["model", "cv_roc_auc", "cv_std", "oob_roc_auc", "test_roc_auc", "test_f1", "test_recall", "test_g_mean"]
    ].copy()

    print("\nСравнение моделей по CV ROC-AUC:")
    print(comparison.to_string(index=False))

    print(f"\n✓ Лучшая модель по CV ROC-AUC: {ensemble_results['best_model_name']}")

    summary["stage_4_6_ensembles"] = {
        "comparison": comparison.to_dict("records"),
        "best_model": ensemble_results["best_model_name"],
        "artifacts": [
            "08_model_comparison_confusion_matrices.png",
            "model_comparison.csv",
            "best_hyperparameters.json",
            "cv_results_random_forest.csv",
            "cv_results_lightgbm.csv",
            "cv_results_soft_voting_rf_lightgbm.csv",
        ],
    }

    # Сохранить сводку
    summary_path = results_dir / "data_processing_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ Результаты сохранены в {summary_path}")

    print("\n" + "=" * 70)
    print("ЗАВЕРШЕНО")
    print("=" * 70)
    print(f"\nАртефакты в {figures_dir}/:")
    for artifact in [a for group in [
        summary["stage_3_decision_tree"]["artifacts"],
        summary["stage_4_6_ensembles"]["artifacts"]
    ] for a in group]:
        artifact_path = figures_dir / artifact if "png" in artifact else results_dir / artifact
        if artifact_path.exists():
            print(f"  ✓ {artifact_path.relative_to(root)}")


if __name__ == "__main__":
    main()
