# -*- coding: utf-8 -*-
"""Модели этапов ML Engineer: Decision Tree и ансамбли."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier

try:  # запуск как модуль: python -m src.run_ml_engineer
    from .common import RANDOM_STATE, build_pipeline
except ImportError:  # запуск как скрипта: python src/run_ml_engineer.py
    from common import RANDOM_STATE, build_pipeline


def _import_lgbm_classifier():
    """Ленивый импорт LightGBM с понятным сообщением об установке."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError(
            "Для моделей LightGBM и Soft Voting требуется пакет lightgbm. "
            "Установите зависимости: pip install -r requirements.txt"
        ) from exc
    return LGBMClassifier


def build_decision_tree_pipeline(
    criterion: str = "gini",
    max_depth: int | None = 3,
    random_state: int = RANDOM_STATE,
):
    """Собрать Pipeline с деревом решений."""
    return build_pipeline(
        DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            random_state=random_state,
        )
    )


def build_random_forest_pipeline(random_state: int = RANDOM_STATE, **params):
    """Собрать Pipeline с Random Forest и OOB-предсказаниями."""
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
    """Собрать Pipeline с LightGBM."""
    LGBMClassifier = _import_lgbm_classifier()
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


def build_voting_pipeline(random_state: int = RANDOM_STATE, rf_n_jobs: int = 1):
    """Собрать soft Voting из Random Forest и LightGBM."""
    LGBMClassifier = _import_lgbm_classifier()
    voting = VotingClassifier(
        estimators=[
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    oob_score=False,
                    n_jobs=rf_n_jobs,
                    random_state=random_state,
                ),
            ),
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    n_jobs=1,
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        ],
        voting="soft",
    )
    return build_pipeline(voting)
