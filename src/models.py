# -*- coding: utf-8 -*-
"""Модели этапов 3–6 (заготовка).

Общая обработка данных этапов 0–2 реализована в ``src/common.py``. Здесь
ML Engineer должен добавить дерево решений (этап 3) и ансамблевые модели
этапов 4–6: Random Forest, LightGBM, Voting/Stacking.

Все модели следует оборачивать в ``common.build_pipeline``, чтобы
преобразования обучались только на train.
"""
from __future__ import annotations

# TODO (ML Engineer, этап 3): дерево решений d=3 и глубокое дерево
#   для анализа переобучения.
# TODO (ML Engineer, этапы 4–6): Random Forest, LightGBM, Voting/Stacking
#   и сетки гиперпараметров.
