# -*- coding: utf-8 -*-
"""Модели этапов 3–6 (заготовка).

Общая обработка данных этапов 0–2 реализована в ``src/common.py``. Здесь
ML Engineer должен добавить дерево решений (этап 3) и ансамблевые модели
этапов 4–6: Random Forest, LightGBM, Voting/Stacking.

Все модели следует оборачивать в ``common.build_pipeline``, чтобы
преобразования обучались только на train.
"""
from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier

from common import RANDOM_STATE, build_pipeline


def build_decision_tree_pipeline(
    criterion: str = "gini",
    max_depth: int | None = 3,
    random_state: int = RANDOM_STATE,
):
    """Дерево решений (этап 3) внутри общего Pipeline."""
    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        random_state=random_state,
    )
    return build_pipeline(model)


def build_random_forest_pipeline(random_state: int = RANDOM_STATE, **params):
    """Random Forest (этап 4). oob_score=True нужен для OOB ROC-AUC."""
    defaults = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "bootstrap": True,
        "oob_score": True,
        "n_jobs": -1,
        "random_state": random_state,
    }
    defaults.update(params)
    return build_pipeline(RandomForestClassifier(**defaults))


def build_lightgbm_pipeline(random_state: int = RANDOM_STATE, **params):
    """LightGBM (этап 4) внутри общего Pipeline."""
    defaults = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": 1,
        "random_state": random_state,
        "verbose": -1,
    }
    defaults.update(params)
    return build_pipeline(LGBMClassifier(**defaults))


def build_voting_pipeline(random_state: int = RANDOM_STATE):
    """Soft Voting из Random Forest и LightGBM (этап 4).

    Имена базовых моделей ``rf`` и ``lightgbm`` используются в сетке
    гиперпараметров (``model__rf__max_depth`` и т. п.).
    """
    voting = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(
                n_estimators=300, oob_score=False, n_jobs=-1, random_state=random_state
            )),
            ("lightgbm", LGBMClassifier(
                n_estimators=300, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, n_jobs=1, random_state=random_state, verbose=-1,
            )),
        ],
        voting="soft",
    )
    return build_pipeline(voting)
