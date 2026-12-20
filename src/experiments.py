# -*- coding: utf-8 -*-
"""Воспроизводимые эксперименты ML Engineer: дерево и ансамбли (этапы 3–4)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import plot_tree

try:  # запуск как модуль: python -m src.run_ml_engineer
    from .common import RANDOM_STATE
    from .metrics import evaluate_classifier, oob_roc_auc
    from .models import (
        build_decision_tree_pipeline,
        build_lightgbm_pipeline,
        build_random_forest_pipeline,
        build_voting_pipeline,
    )
except ImportError:  # запуск как скрипта: python src/run_ml_engineer.py
    from common import RANDOM_STATE
    from metrics import evaluate_classifier, oob_roc_auc
    from models import (
        build_decision_tree_pipeline,
        build_lightgbm_pipeline,
        build_random_forest_pipeline,
        build_voting_pipeline,
    )


def _slugify_model_name(name: str) -> str:
    """Преобразовать имя модели в безопасный суффикс имени файла."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _prepare_output_dirs(
    results_dir: str | Path | None,
    figures_dir: str | Path | None,
) -> tuple[Path | None, Path | None]:
    results_path = Path(results_dir) if results_dir is not None else None
    figures_path = Path(figures_dir) if figures_dir is not None else None
    if results_path is not None:
        results_path.mkdir(parents=True, exist_ok=True)
    if figures_path is not None:
        figures_path.mkdir(parents=True, exist_ok=True)
    return results_path, figures_path


def _metric_row(
    model_name: str,
    split_name: str,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {"model": model_name, "split": split_name, **metrics}


def _save_tree_figure(pipeline, figures_dir: Path) -> None:
    classifier = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(23, 13))
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=["0: нет поездки", "1: поездка"],
        filled=True,
        rounded=True,
        proportion=True,
        impurity=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Decision Tree, criterion=gini, max_depth=3")
    fig.savefig(figures_dir / "05_decision_tree_depth3.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_tree_confusion_matrices(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, X, y, title in (
        (axes[0], X_train, y_train, "Train"),
        (axes[1], X_test, y_test, "Test"),
    ):
        ConfusionMatrixDisplay.from_estimator(
            model,
            X,
            y,
            labels=[0, 1],
            display_labels=["0: нет поездки", "1: поездка"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(f"Матрица ошибок: {title}")
    fig.tight_layout()
    fig.savefig(figures_dir / "06_decision_tree_confusion_matrices.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_decision_tree_experiment(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    results_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Обучить depth-3 деревья, сравнить критерии и показать переобучение."""
    results_path, figures_path = _prepare_output_dirs(results_dir, figures_dir)
    criterion_models: dict[str, Any] = {}
    criterion_rows: list[dict[str, Any]] = []

    for criterion in ("gini", "entropy"):
        model = build_decision_tree_pipeline(
            criterion=criterion, max_depth=3, random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        criterion_models[criterion] = model
        for split_name, X, y in (
            ("train", X_train, y_train),
            ("test", X_test, y_test),
        ):
            criterion_rows.append(
                _metric_row(
                    f"Decision Tree ({criterion}, depth=3)",
                    split_name,
                    evaluate_classifier(model, X, y),
                )
            )

    criterion_table = pd.DataFrame(criterion_rows)
    selected_model = criterion_models["gini"]
    entropy_model = criterion_models["entropy"]
    feature_names = selected_model.named_steps["preprocessor"].get_feature_names_out()
    gini_importance = selected_model.named_steps["model"].feature_importances_
    entropy_importance = entropy_model.named_steps["model"].feature_importances_
    importance_table = pd.DataFrame(
        {
            "feature": feature_names,
            "gini_normalized_impurity_decrease": gini_importance,
            "entropy_normalized_information_gain": entropy_importance,
        }
    ).sort_values("entropy_normalized_information_gain", ascending=False, ignore_index=True)

    depth_rows: list[dict[str, Any]] = []
    depth_values: list[int | None] = [1, 2, 3, 4, 5, 8, 12, None]
    depth_models: dict[int | None, Any] = {}
    for depth in depth_values:
        model = build_decision_tree_pipeline(
            criterion="gini", max_depth=depth, random_state=RANDOM_STATE
        )
        model.fit(X_train, y_train)
        depth_models[depth] = model
        for split_name, X, y in (
            ("train", X_train, y_train),
            ("test", X_test, y_test),
        ):
            depth_rows.append(
                {
                    "max_depth": "unbounded" if depth is None else depth,
                    **_metric_row(
                        "Decision Tree (gini)",
                        split_name,
                        evaluate_classifier(model, X, y),
                    ),
                }
            )
    depth_table = pd.DataFrame(depth_rows)
    deep_model = depth_models[None]

    if results_path is not None:
        criterion_table.to_csv(results_path / "decision_tree_criterion_comparison.csv", index=False)
        depth_table.to_csv(results_path / "decision_tree_depth_metrics.csv", index=False)
        importance_table.to_csv(results_path / "decision_tree_feature_importance.csv", index=False)

    if figures_path is not None:
        _save_tree_figure(selected_model, figures_path)
        _save_tree_confusion_matrices(
            selected_model, X_train, y_train, X_test, y_test, figures_path
        )
        plot_depth_overfit(depth_table, figures_path / "07_decision_tree_depth_overfit.png")

    return {
        "criterion_table": criterion_table,
        "depth_table": depth_table,
        "feature_importance": importance_table,
        "selected_model": selected_model,
        "deep_model": deep_model,
        "criterion_models": criterion_models,
        "depth_models": depth_models,
    }


def plot_depth_overfit(depth_table: pd.DataFrame, output_path: str | Path) -> None:
    """Сохранить кривые train/test ROC-AUC и G-mean по глубине дерева."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot_data = depth_table.copy()
    plot_data["depth_label"] = plot_data["max_depth"].astype(str)
    order = ["1", "2", "3", "4", "5", "8", "12", "unbounded"]
    for ax, metric, title in (
        (axes[0], "roc_auc", "ROC-AUC"),
        (axes[1], "g_mean", "G-mean"),
    ):
        for split_name, color, marker in (
            ("train", "#4C72B0", "o"),
            ("test", "#DD8452", "s"),
        ):
            subset = plot_data[plot_data["split"] == split_name].set_index("depth_label")
            ax.plot(
                order,
                subset.loc[order, metric],
                marker=marker,
                color=color,
                label=split_name,
            )
        ax.set_title(f"{title} в зависимости от глубины")
        ax.set_xlabel("max_depth")
        ax.set_ylabel(title)
        ax.grid(alpha=0.25)
        ax.legend()
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _cv_summary(search: GridSearchCV) -> tuple[float, float, float, float]:
    index = int(search.best_index_)
    cv_results = search.cv_results_
    return (
        float(cv_results["mean_test_roc_auc"][index]),
        float(cv_results["std_test_roc_auc"][index]),
        float(cv_results["mean_test_f1"][index]),
        float(cv_results["mean_test_recall"][index]),
    )


def _comparison_row(
    name: str,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_mean: float,
    cv_std: float,
    cv_f1: float,
    cv_recall: float,
    oob_score: float | None = None,
) -> dict[str, Any]:
    test_metrics = evaluate_classifier(model, X_test, y_test)
    return {
        "model": name,
        "cv_roc_auc": cv_mean,
        "cv_std": cv_std,
        "cv_f1": cv_f1,
        "cv_recall": cv_recall,
        "oob_roc_auc": oob_score,
        "test_roc_auc": test_metrics["roc_auc"],
        "test_f1": test_metrics["f1"],
        "test_recall": test_metrics["recall"],
        "test_g_mean": test_metrics["g_mean"],
        "test_precision": test_metrics["precision"],
        "test_specificity": test_metrics["specificity"],
        "test_accuracy": test_metrics["accuracy"],
    }


def _save_ensemble_confusion_matrices(
    fitted_models: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (name, model) in zip(axes.flat, fitted_models.items()):
        ConfusionMatrixDisplay.from_estimator(
            model,
            X_test,
            y_test,
            labels=[0, 1],
            display_labels=["0", "1"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(name)
    for ax in axes.flat[len(fitted_models) :]:
        ax.set_visible(False)
    figure.suptitle("Матрицы ошибок на отложенной тестовой выборке", y=1.01)
    figure.tight_layout()
    figure.savefig(figures_path / "08_model_comparison_confusion_matrices.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def run_ensemble_comparison(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    results_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Подобрать RF, LightGBM и soft Voting по CV ROC-AUC и сравнить на test."""
    results_path, figures_path = _prepare_output_dirs(results_dir, figures_dir)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall"}
    searches: dict[str, GridSearchCV] = {
        "Random Forest": GridSearchCV(
            build_random_forest_pipeline(random_state=random_state, n_jobs=1),
            param_grid={
                "model__n_estimators": [250, 500],
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 3],
                "model__max_features": ["sqrt", 0.7],
            },
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        ),
        "LightGBM": GridSearchCV(
            build_lightgbm_pipeline(random_state=random_state),
            param_grid={
                "model__n_estimators": [200, 400],
                "model__learning_rate": [0.03, 0.07],
                "model__num_leaves": [15, 31],
                "model__max_depth": [-1, 8],
            },
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        ),
        "Soft Voting (RF + LightGBM)": GridSearchCV(
            build_voting_pipeline(random_state=random_state, rf_n_jobs=1),
            param_grid={
                "model__rf__max_depth": [None, 12],
                "model__rf__min_samples_leaf": [1, 3],
                "model__lightgbm__n_estimators": [200, 400],
                "model__lightgbm__num_leaves": [15, 31],
            },
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        ),
    }

    fitted: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, search in searches.items():
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        cv_mean, cv_std, cv_f1, cv_recall = _cv_summary(search)
        oob = (
            oob_roc_auc(search.best_estimator_, y=y_train)
            if name == "Random Forest"
            else None
        )
        rows.append(
            _comparison_row(
                name,
                search.best_estimator_,
                X_test,
                y_test,
                cv_mean,
                cv_std,
                cv_f1,
                cv_recall,
                oob,
            )
        )

    # Decision Tree d=3 is a non-tuned baseline for the ensemble comparison.
    tree = build_decision_tree_pipeline(
        criterion="gini", max_depth=3, random_state=random_state
    )
    tree_cv = cross_validate(
        tree,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    tree.fit(X_train, y_train)
    fitted["Decision Tree (gini, depth=3)"] = tree
    rows.append(
        _comparison_row(
            "Decision Tree (gini, depth=3)",
            tree,
            X_test,
            y_test,
            float(tree_cv["test_roc_auc"].mean()),
            float(tree_cv["test_roc_auc"].std(ddof=0)),
            float(tree_cv["test_f1"].mean()),
            float(tree_cv["test_recall"].mean()),
        )
    )

    comparison = pd.DataFrame(rows)
    best_index = int(comparison["cv_roc_auc"].idxmax())
    comparison["selected_by_cv"] = False
    comparison.loc[best_index, "selected_by_cv"] = True
    best_name = str(comparison.loc[best_index, "model"])

    cv_result_files: list[str] = []
    if results_path is not None:
        comparison.sort_values("cv_roc_auc", ascending=False).to_csv(
            results_path / "model_comparison.csv", index=False
        )
        best_params = {name: search.best_params_ for name, search in searches.items()}
        (results_path / "best_hyperparameters.json").write_text(
            json.dumps(best_params, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for name, search in searches.items():
            filename = f"cv_results_{_slugify_model_name(name)}.csv"
            pd.DataFrame(search.cv_results_).to_csv(
                results_path / filename, index=False
            )
            cv_result_files.append(filename)

    if figures_path is not None:
        _save_ensemble_confusion_matrices(fitted, X_test, y_test, figures_path)

    return {
        "comparison": comparison.sort_values("cv_roc_auc", ascending=False, ignore_index=True),
        "best_model_name": best_name,
        "best_estimator": fitted[best_name],
        "fitted_models": fitted,
        "searches": searches,
        "cv_result_files": cv_result_files,
    }
