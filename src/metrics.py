# -*- coding: utf-8 -*-
"""Метрики для этапов ML Engineer: дерево решений и ансамбли."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_classifier(model: Any, X: Any, y: Any) -> dict[str, float]:
    """Рассчитать метрики бинарного классификатора для заданной выборки.

    ROC-AUC рассчитывается по вероятности класса 1, остальные метрики — по
    предсказанным классам. Specificity — recall для отрицательного класса 0.
    """
    y_true = np.asarray(y).astype(int)
    y_pred = np.asarray(model.predict(X)).astype(int)
    y_proba = np.asarray(model.predict_proba(X))[:, 1]

    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    specificity = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": recall,
        "specificity": specificity,
        "g_mean": float(np.sqrt(recall * specificity)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def confusion_matrix_dict(model: Any, X: Any, y: Any) -> dict[str, int]:
    """Вернуть TN, FP, FN и TP в удобном для JSON виде."""
    matrix = confusion_matrix(y, model.predict(X), labels=[0, 1])
    return {
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }


def oob_roc_auc(
    model: Pipeline,
    y: Any | None = None,
) -> float | None:
    """Рассчитать OOB ROC-AUC для обученного Random Forest Pipeline.

    ``RandomForestClassifier.oob_score_`` — это accuracy, поэтому для
    ROC-AUC используется именно ``oob_decision_function_``. Для расчёта
    необходимы истинные метки ``y`` обучающей выборки.
    """
    if not hasattr(model, "named_steps"):
        return None

    base_model = model.named_steps.get("model")
    oob_proba = getattr(base_model, "oob_decision_function_", None)
    if oob_proba is None or y is None:
        return None

    probabilities = np.asarray(oob_proba, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        return None
    y_true = np.asarray(y).astype(int)
    pos_proba = probabilities[:, 1]
    valid = np.isfinite(pos_proba)
    if int(valid.sum()) == 0:
        return None
    try:
        return float(roc_auc_score(y_true[valid], pos_proba[valid]))
    except ValueError:
        return None
