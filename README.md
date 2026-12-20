# Предсказание завершения поездки такси после получения оффера

![Вариант](https://img.shields.io/badge/Вариант-2-blue)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-brightgreen)
![SHAP](https://img.shields.io/badge/SHAP-0.49.1-purple)
![Tests](https://img.shields.io/badge/pytest-7%20passed-success)

**Лабораторная работа № 6.** Деревья решений и ансамблевые методы.  
**Набор данных:** [`taxi_data.csv`](data/README.md) — учебный датасет заказов такси (прилагается к ЛР № 6 в СДО; публичной ссылки нет, сам CSV в репозиторий не загружается).  
**Методы варианта 2:** `Decision Tree` (baseline) · `Random Forest` · `LightGBM` · `Soft Voting (RF + LightGBM)`.

> В отличие от базового шаблона с ноутбуками, весь рабочий пайплайн проекта (этапы 0–5) вынесен в воспроизводимые CLI-скрипты в `src/` с модульными тестами в `tests/`.

---

## Аннотация

Цель проекта — предсказать, состоится ли поездка на такси после получения оффера (бинарная классификация по целевой переменной `flag_trip`). После очистки от пустых строк и заказов без оффера моделируемая выборка составила **4 902 наблюдения** со сбалансированными классами (`50.88%` vs `49.12%`, коэффициент дисбаланса `0.966`). Построен воспроизводимый `sklearn.pipeline.Pipeline` со стратифицированным разбиением `train/test` до предобработки, обучены базовое дерево решений (`max_depth=3`), `Random Forest`, `LightGBM` и `Soft Voting (RF + LightGBM)` с подбором гиперпараметров по 5-фолдовой кросс-валидации. Лучший результат по CV ROC-AUC показал **`Random Forest`** (`CV ROC-AUC = 0.6942`, `OOB ROC-AUC = 0.6954`, `Test ROC-AUC = 0.6991`, `Test F1 = 0.6705`, `Test Recall = 0.7241`); по важности признаков и SHAP наибольший вклад в прогноз дают координаты заказа (`lat`, `long`), расстояние до центра города (`distance_to_center_km`), задержка до оффера (`offer_delay_min`, `offer_delay_log`) и час заказа (`order_hour`).

---

## Набор данных

| Параметр | Значение |
|---|---|
| Файл | `taxi_data.csv` (локально в `data/`, не коммитится) |
| Исходный размер | `5 969` строк × `10` колонок (`813 175` байт) |
| SHA-256 | `e61628f67b5e1d05f2921a92ee01c21f8178362e938b33c5ebc29643bafc48a0` |
| Период и география | 19–25 мая 2025 (офферы — до 30 мая), Москва, Санкт-Петербург, Казань, Краснодар |
| Моделируемая выборка | `4 902` заказа с полученным оффером |
| Баланс классов | класс `0`: `2 494` (`50.88%`), класс `1`: `2 408` (`49.12%`), коэффициент дисбаланса **`0.966`** (< 3:1) |
| Источник и лицензия | Учебный материал курса (СДО); открытой лицензии нет, публикация набора запрещена |

Подробное описание колонок, пропусков и аномалий вынесено в [`data/README.md`](data/README.md).

**Подготовка локальной копии датасета:**

```bash
python src/download_data.py --variant V2 --source <путь_к_скачанному_taxi_data.csv>
```

Скрипт копирует файл в `data/taxi_data.csv`, проверяет схему, количество строк и контрольную сумму SHA-256.

---

## Установка и запуск

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python src/download_data.py --variant V2 --source <путь_к_taxi_data.csv_из_СДО>
```

Полный прогон всех этапов **одной командой** из корня репозитория (активный интерпретатор — `.venv`):

```bash
# Всё сразу: этапы 0–2 + 3–4 + 5 + тесты
python src/run_pipeline.py --run-tests

# Или выборочно нужные этапы (data / 0-2, ml / 3-4, analysis / 5)
python src/run_pipeline.py --stages data,ml
python src/run_pipeline.py --stages 0-2 --skip-figures
python src/run_pipeline.py --data <путь_к_taxi_data.csv>
```

При необходимости любой этап можно запустить отдельно:

```bash
# Этапы 0–2: очистка, EDA, 4 графика в figures/, CSV и data_processing_summary.json в results/
python src/run_data_processing.py

# Этапы 3–4: Decision Tree, Random Forest, LightGBM, Soft Voting, подбор гиперпараметров,
#            графики 05–08 в figures/, сводка ml_engineer_summary.json и models/best_model.joblib
python src/run_ml_engineer.py

# Этап 5: feature_importances_ и SHAP TreeExplainer для лучшей модели, графики 09–10 и CSV в results/
python src/run_data_analysis.py

# Проверка тестами (этапы 0–2)
python -m pytest -q
```

> В VS Code убедитесь, что выбран интерпретатор **`.venv\Scripts\python.exe`** (`Ctrl+Shift+P` → `Python: Select Interpreter`), чтобы `shap` и `lightgbm` загружались из проектного окружения.  
> Для `src/run_data_processing.py` доступны флаги `--data`, `--figures-dir`, `--results-dir`, `--skip-figures`, `--test-size`, `--random-state`.  
> Запуск `python src/common.py` также автоматически передаёт управление в `src/run_data_processing.py`.

---

## Структура репозитория

```text
.
├── README.md
├── requirements.txt                    # зафиксированные зависимости проекта
├── .gitignore                          # исключает data/*, .venv/, figures/*.png, results/*.{csv,json}, models/*.joblib
├── data/
│   └── README.md                       # описание схемы, качества и способа получения датасета
├── src/
│   ├── common.py                       # очистка, инженерия признаков, split, preprocessor, Pipeline
│   ├── download_data.py                # копирование и валидация локального taxi_data.csv
│   ├── run_pipeline.py                 # единый CLI-оркестратор этапов 0–5 и pytest
│   ├── run_data_processing.py          # CLI-пайплайн этапов 0–2 (Data Engineer)
│   ├── models.py                       # фабрики пайплайнов: Decision Tree, RF, LightGBM, Soft Voting
│   ├── metrics.py                      # ROC-AUC, F1, Recall, Specificity, G-mean, CM, OOB ROC-AUC
│   ├── experiments.py                  # эксперименты дерева и ансамблей (GridSearchCV + CV)
│   ├── run_ml_engineer.py              # CLI-пайплайн этапов 3–4 (ML Engineer)
│   └── run_data_analysis.py            # CLI-скрипт этапа 5: feature_importances_ и SHAP (Data Analyst)
├── tests/
│   ├── test_common.py                  # 5 юнит-тестов обработки данных и Pipeline
│   └── test_pipeline.py                # 2 теста CLI-пайплайна этапов 0–2 на синтетическом CSV
├── figures/                            # генерируемые графики 01–10 (.gitkeep в git)
├── results/                            # генерируемые CSV и JSON-сводки (.gitkeep в git)
└── models/                             # обученная модель best_model.joblib (.gitkeep в git)
```

---

## Пайплайн

```text
data/taxi_data.csv (5 969 × 10)
        │
        ▼  clean_data()  — минус 142 пустые строки и 925 заказов без оффера
4 902 × 10 (flag_trip: 0 = 2 494 | 1 = 2 408, ratio = 0.966)
        │
        ▼  add_features() — только признаки, известные на момент оффера
11 признаков (10 числовых + city)
        │
        ▼  train_test_split(test_size=0.2, stratify=y, random_state=42)
train: 3 921 (49.12%)   │   test: 981 (49.13%)
        │
        ▼  ColumnTransformer внутри Pipeline (fit только на train)
14 признаков: SimpleImputer(median) + StandardScaler (10 num)
              SimpleImputer(most_frequent) + OneHotEncoder (4 city)
        │
        ├──► Этап 3: Decision Tree (gini / entropy, глубина 1..unbounded)
        ├──► Этап 4: 5-fold StratifiedKFold GridSearchCV (RF, LightGBM, Soft Voting)
        └──► Этап 5: feature_importances_ + SHAP TreeExplainer (Random Forest)
```

---

## Обработка данных (этапы 0–2)

### Этап 0. Загрузка, пропуски и очистка

| Шаг | Результат |
|---|---|
| Исходный файл | `5 969 × 10`, пропуски присутствуют во всех `10` колонках |
| Полностью пустые строки | `142` (все поля `NaN`, они же `141` полный дубликат) — удалены |
| Заказы без оффера | `925` (`offer_time` пропущен, у всех `flag_trip = 0`) — исключены из моделируемой популяции «после оффера» |
| Моделируемая выборка | `4 902 × 10`; дубликатов среди непустых строк нет |
| Оставшиеся пропуски | `assign_time` (`1 097`), `arrive_time` (`2 247`), `trip_time` (`2 494`) — пост-офферные события, исключены из `X` |
| Баланс классов | класс `0`: `2 494` (`50.88%`), класс `1`: `2 408` (`49.12%`), дисбаланс `0.966` — SMOTE и `class_weight` не требуются |
| Аномальные задержки | `781` запись (`15.9%`) с `offer_time − order_time` от `2.0` до `5.0` сут. — сохранены и помечены флагом `offer_delay_anomaly` |

### Этап 1. Разведочный анализ (EDA) и инженерия признаков

Добавлено **8 производных признаков** (используются только данные, известные к моменту получения оффера):
- календарные: `order_hour`, `order_weekday`, `is_weekend`, `order_day`;
- задержка до оффера: `offer_delay_min`, `offer_delay_log` (`log1p`), `offer_delay_anomaly` (`> 24 ч`);
- география: `distance_to_center_km` (формула гаверсинуса до центра города).

| Фактор | Группа | Заказов | Доля поездок (`flag_trip = 1`) |
|---|---|---|---|
| **Город (`city`)** | Казань | 621 | **55.88%** |
| | Москва | 2 257 | 52.90% |
| | Краснодар | 489 | 43.35% |
| | Санкт-Петербург | 1 535 | 42.67% |
| **Задержка до оффера** | 0–5 мин | 1 917 | 52.58% |
| | 5–10 мин | 2 113 | 51.06% |
| | 10–15 мин | 91 | 52.75% |
| | > 15 мин (аномалия > 24 ч) | 781 | **34.96%** |
| **Расстояние до центра** | Q1 (ближе всего) | 1 226 | **53.83%** |
| | Q2 | 1 225 | 53.06% |
| | Q3 | 1 225 | 50.61% |
| | Q4 (дальше всего) | 1 226 | **38.99%** |

Дополнительно: пик доли поездок по часу — `13:00` (`58.2%`, `201` заказ), минимум — `15:00` (`43.9%`, `239` заказов); выходные — `52.48%` (`1 269` заказов), будни — `47.95%` (`3 633` заказа).  
Графики (локально в `figures/`): `01_target_distribution.png`, `02_numeric_distributions.png`, `03_city_counts.png`, `04_target_relationships.png`.

### Этап 2. Признаки, защита от утечек и Pipeline

- **В `X` входят 11 признаков:** `lat`, `long`, `distance_to_center_km`, `order_hour`, `order_weekday`, `is_weekend`, `order_day`, `offer_delay_min`, `offer_delay_log`, `offer_delay_anomaly`, `city`.
- **Исключены (защита от утечек):** `id_order`, сырые метки `order_time`/`offer_time`, пост-офферные события `assign_time`, `arrive_time`, `trip_time` (и сам факт их отсутствия), цель `flag_trip`.
- **Разбиение до предобработки:** `train_test_split(test_size=0.2, stratify=y, random_state=42)` → `train` `3 921`, `test` `981`.
- **Предобработка в `Pipeline`:** для числовых признаков `SimpleImputer(median)` + `StandardScaler` (деревьям масштаб не критичен, но нужен для совместимости с линейными моделями и единого `Pipeline`), для `city` — `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`. Итог: `14` столбцов, `NaN = 0`.
- **Сводка и тесты:** `results/data_processing_summary.json` и 6 CSV-таблиц; `pytest` — **`7 passed`**.

---

## Дерево решений (этап 3)

### Сравнение критериев `gini` и `entropy` (`max_depth = 3`)

На глубине `3` оба критерия дают идентичное разбиение и метрики:

| Модель | Выборка | ROC-AUC | F1 | Recall | Specificity | G-mean | Precision | Accuracy |
|---|---|---|---|---|---|---|---|---|
| `Decision Tree (gini, depth=3)` | train | `0.6228` | `0.6594` | `0.7825` | `0.4296` | `0.5798` | `0.5698` | `0.6029` |
| `Decision Tree (gini, depth=3)` | test | `0.6019` | `0.6554` | `0.8071` | `0.3667` | `0.5440` | `0.5518` | `0.5831` |
| `Decision Tree (entropy, depth=3)` | train | `0.6228` | `0.6594` | `0.7825` | `0.4296` | `0.5798` | `0.5698` | `0.6029` |
| `Decision Tree (entropy, depth=3)` | test | `0.6019` | `0.6554` | `0.8071` | `0.3667` | `0.5440` | `0.5518` | `0.5831` |

- **Матрица ошибок (`depth=3`, `gini`):**
  - `train`: `TN = 857`, `FP = 1 138`, `FN = 419`, `TP = 1 507`;
  - `test`: `TN = 183`, `FP = 316`, `FN = 93`, `TP = 389` (модель склонна завышать класс `1` — высокий `Recall = 0.8071`, но низкая `Specificity = 0.3667`).
- **Информационный выигрыш (нормированная важность узлов на `depth=3`):** `lat` (`0.7381` gini / `0.7163` IG), `offer_delay_log` (`0.2150` / `0.1714`), `distance_to_center_km` (`0.0315` / `0.0404`), `long` (`0.0154` / `0.0718`); остальные признаки не попали в дерево глубины `3`.

### Анализ переобучения по глубине (`gini`)

| `max_depth` | Train ROC-AUC | Test ROC-AUC | Разрыв (`train − test`) |
|---|---|---|---|
| `1` | `0.5596` | `0.5611` | `-0.0015` |
| `2` | `0.6063` | `0.5973` | `+0.0090` |
| `3` | `0.6228` | `0.6019` | `+0.0208` |
| `4` | `0.6417` | `0.5949` | `+0.0469` |
| `5` | `0.6609` | `0.6184` | `+0.0425` |
| `8` | `0.7418` | `0.6412` | `+0.1006` |
| `12` | `0.8725` | **`0.6613`** | `+0.2112` |
| `unbounded` | **`1.0000`** | `0.5895` | **`+0.4105`** |

Без ограничения глубины дерево полностью запоминает обучающую выборку (`Train ROC-AUC = 1.0000`), но теряет обобщающую способность (`Test ROC-AUC` падает до `0.5895`, разрыв `0.4105`). Оптимальный баланс у одиночного дерева достигается около `max_depth = 12` (`0.6613`), но даже там переобучение уже заметно (`0.2112`).

Графики (локально в `figures/`): `05_decision_tree_depth3.png`, `06_decision_tree_confusion_matrices.png`, `07_decision_tree_depth_overfit.png`.

---

## Сравнение с ансамблями (этапы 4–6)

Гиперпараметры подбирались через 5-фолдовый `StratifiedKFold` `GridSearchCV` по `scoring = {roc_auc, f1, recall}`, `refit = "roc_auc"`. Выбор лучшей модели выполнен **строго по `CV ROC-AUC`**, отложенная тестовая выборка использовалась для итоговой оценки.

| Модель | CV ROC-AUC | OOB ROC-AUC | Test ROC-AUC | Test F1 | Test Recall |
|---|---|---|---|---|---|
| **Random Forest** *(лучшая)* | **`0.6942`** | **`0.6954`** | **`0.6991`** | `0.6705` | `0.7241` |
| Soft Voting (`RF + LightGBM`) | `0.6884` | — | `0.6976` | `0.6748` | `0.7448` |
| LightGBM | `0.6689` | — | `0.6885` | **`0.6837`** | `0.7510` |
| Decision Tree (`gini`, `d = 3`) | `0.6039` | — | `0.6019` | `0.6554` | `0.8071` |

*Дополнительные метрики:*

| Модель | CV std | CV F1 | CV Recall | Test G-mean | Test Accuracy |
|---|---|---|---|---|---|
| **Random Forest** | `0.0063` | `0.6440` | `0.6693` | `0.6476` | `0.6504` |
| Soft Voting (`RF + LightGBM`) | `0.0076` | `0.6485` | `0.6916` | `0.6418` | `0.6473` |
| LightGBM | `0.0129` | `0.6369` | `0.6745` | **`0.6538`** | **`0.6585`** |
| Decision Tree (`gini`, `d = 3`) | `0.0118` | `0.6392` | `0.7555` | `0.5440` | `0.5831` |

- **Выбранная модель:** **`Random Forest`** — даёт **+0.0903** к CV ROC-AUC и **+0.0972** к Test ROC-AUC относительно базового дерева (`d = 3`), а также наименьший разброс по фолдам (`std = 0.0063`). `OOB ROC-AUC = 0.6954` хорошо согласуется с `CV ROC-AUC = 0.6942` и `Test ROC-AUC = 0.6991`, что подтверждает отсутствие заметного переобучения.
- **Эффект `Soft Voting (RF + LightGBM)`:** мягкое голосование не превзошло лучший одиночный `Random Forest` по ROC-AUC (`0.6884` vs `0.6942` на CV и `0.6976` vs `0.6991` на тесте), так как более слабый `LightGBM` (`0.6689` на CV) немного тянет усреднённую вероятность вниз; при этом по `Test F1` и `Test Recall` `LightGBM` и `Soft Voting` чуть выше.
- **Лучшие гиперпараметры** (`results/best_hyperparameters.json`):
  - `Random Forest`: `n_estimators=500`, `max_depth=None`, `min_samples_leaf=1`, `max_features="sqrt"`;
  - `LightGBM`: `n_estimators=200`, `learning_rate=0.07`, `num_leaves=15`, `max_depth=-1`;
  - `Soft Voting`: `rf__max_depth=None`, `rf__min_samples_leaf=1`, `lightgbm__n_estimators=200`, `lightgbm__num_leaves=15`.
- **Матрица ошибок лучшей модели (`Random Forest`, `test` = `981`):** `TN = 289`, `FP = 210`, `FN = 133`, `TP = 349`. По сравнению с базовым деревом число ложных срабатываний (`FP`) сократилось с `316` до `210`.

График (локально в `figures/`): `08_model_comparison_confusion_matrices.png`. Сводка: `results/ml_engineer_summary.json`, `results/model_comparison.csv`, модель: `models/best_model.joblib`.

---

## Интерпретация (этап 5)

| Признак | `feature_importances_` (RF) | `mean \|SHAP\|` (класс 1) |
|---|---|---|
| `lat` | `0.1676` | `0.0364` |
| `distance_to_center_km` | `0.1551` | `0.0257` |
| `long` | `0.1491` | `0.0265` |
| `offer_delay_log` | `0.1373` | `0.0222` |
| `offer_delay_min` | `0.1363` | `0.0230` |
| `order_hour` | `0.1240` | `0.0215` |
| `order_weekday` | `0.0454` | `0.0197` |
| `order_day` | `0.0447` | `0.0188` |
| `city_Москва` / `city_Санкт-Петербург` | `0.0086` / `0.0073` | `0.0091` / `0.0098` |
| `is_weekend` | `0.0077` | `0.0070` |
| `offer_delay_anomaly` | `0.0069` | `0.0048` |
| `city_Казань` / `city_Краснодар` | `0.0052` / `0.0048` | `0.0037` / `0.0049` |

Оба метода (`feature_importances_` и `SHAP TreeExplainer`) согласованно выделяют **три главные группы факторов**: пространственные (`lat`, `distance_to_center_km`, `long`), задержку до оффера (`offer_delay_min`, `offer_delay_log`) и время заказа (`order_hour`). Это подтверждает наблюдения EDA этапа 1, где наиболее сильные различия доли поездок наблюдались по удалённости от центра (`53.8%` в `Q1` против `39.0%` в `Q4`) и при аномальной задержке до оффера (`35.0%` против `51.1–52.8%`). При этом one-hot признаки городов `city_*` и бинарный флаг `offer_delay_anomaly` получили небольшой вес в деревьях не из-за отсутствия связи с целью, а из-за перераспределения важности на непрерывные признаки (`lat`/`long` однозначно разделяют города, а `offer_delay_min`/`offer_delay_log` содержат порог аномалии). В совокупности ансамбли существенно превзошли одиночное дерево именно за счёт учёта нелинейных комбинаций географии, задержки и времени заказа.

Графики (локально в `figures/`): `09_rf_feature_importance_top15.png`, `10_rf_shap_summary.png`. Таблицы: `results/rf_feature_importance.csv`, `results/rf_shap_importance.csv`.

---

## Ограничения и развитие

- **Короткое временное окно и малая география:** `4 902` заказа за 19–25 мая 2025 года в четырёх городах не позволяют оценить сезонность, праздники и долгосрочный дрейф; случайный split вместо временной валидации может слегка завышать оценку на будущих периодах.
- **Ограниченный набор признаков:** отсутствуют координаты точки назначения, цена/тариф, расчётная длительность поездки и характеристики водителя — отсюда потолок качества около `ROC-AUC ≈ 0.70`.
- **Аномальные задержки оффера (`> 24 ч`):** `781` запись (`15.9%`) имеет задержку `2.0–5.0` сут.; требуется отдельное уточнение природы этих логов (особенность сбора данных или реальные предзаказы).
- **Заказы без оффера и пост-офферные поля:** `925` заказов без оффера исключены из популяции; `assign_time`, `arrive_time`, `trip_time` не используются во избежание утечки.
- **Улучшения для продакшена:** временная валидация и мониторинг дрейфа, калибровка вероятностей и подбор порога классификации под бизнес-стоимость `FP`/`FN`, отдельное тюнинг-пространство для `Soft Voting` и добавление `Stacking`, автоматический контроль качества входных данных и регулярное переобучение.

---

> Примечание: набор данных `taxi_data.csv`, презентация и персональные данные участников в репозиторий не выкладываются.
