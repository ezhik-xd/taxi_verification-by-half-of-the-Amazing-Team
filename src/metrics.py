from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline


def evaluate_classifier(
    model: Any,
    X: Any,
    y: Any,
) -> dict[str, float]:
    """Расчет стандартного набора метрик классификации для бинарного класса.

    Вычисляет ROC-AUC, F1, Recall (sensitivity), Specificity, Precision и Accuracy.
    Используется для оценки деревьев и ансамблей.
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    roc_auc = float(roc_auc_score(y, y_proba))
    recall = float(recall_score(y, y_pred, pos_label=1))
    specificity = float(recall_score(y, y_pred, pos_label=0))
    g_mean = float(np.sqrt(recall * specificity))
    precision = float(precision_score(y, y_pred, pos_label=1))
    f1 = float(f1_score(y, y_pred, pos_label=1))
    accuracy = float((y_pred == y).mean())

    return {
        "roc_auc": roc_auc,
        "f1": f1,
        "recall": recall,
        "specificity": specificity,
        "g_mean": g_mean,
        "precision": precision,
        "accuracy": accuracy,
    }


def oob_roc_auc(model: Pipeline) -> float | None:
    """Получить OOB (Out-of-Bag) ROC-AUC для Random Forest, если доступен.

    Возвращает None, если модель это не случайный лес или OOB оценка не была вычислена.
    """
    if not hasattr(model, "named_steps"):
        return None
    base_model = model.named_steps.get("model")
    if base_model is None or not hasattr(base_model, "oob_score_"):
        return None
    return float(base_model.oob_score_)
