# -*- coding: utf-8 -*-
"""Единый CLI-пайплайн проекта:
Запускает существующие этапы:
    1. data     (этапы 0–2) — src/run_data_processing.py
    2. ml       (этапы 3–4) — src/run_ml_engineer.py
    3. analysis (этап 5)    — src/run_data_analysis.py
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")

try:  # запуск как модуль: python -m src.run_pipeline
    from .common import resolve_data_path
except ImportError:  # запуск как скрипта: python src/run_pipeline.py
    from common import resolve_data_path

ROOT = Path(__file__).resolve().parents[1]

STAGE_ALIASES: dict[str, str] = {
    "data": "data",
    "0-2": "data",
    "eda": "data",
    "ml": "ml",
    "3-4": "ml",
    "models": "ml",
    "analysis": "analysis",
    "5": "analysis",
    "shap": "analysis",
}
STAGE_ORDER = ("data", "ml", "analysis")
STAGE_LABELS = {
    "data": "Этапы 0–2 (Data Engineer): очистка, EDA, split и Pipeline",
    "ml": "Этапы 3–4 (ML Engineer): Decision Tree, RF, LightGBM, Soft Voting",
    "analysis": "Этап 5 (Data Analyst): feature_importances_ и SHAP TreeExplainer",
}
STAGE_PACKAGES = {
    "data": ("pandas", "numpy", "sklearn", "matplotlib", "seaborn"),
    "ml": ("lightgbm", "joblib", "sklearn", "matplotlib"),
    "analysis": ("shap", "joblib", "seaborn", "matplotlib"),
}


def parse_stages(raw: str) -> list[str]:
    """Разобрать аргумент ``--stages`` в упорядоченный список уникальных этапов."""
    text = raw.strip().lower()
    if not text or text == "all":
        return list(STAGE_ORDER)

    selected: set[str] = set()
    for token in (part.strip() for part in text.split(",")):
        if not token:
            continue
        canonical = STAGE_ALIASES.get(token)
        if canonical is None:
            valid = ", ".join(["all", *STAGE_ORDER, "0-2", "3-4", "5", "eda", "models", "shap"])
            raise ValueError(f"Неизвестный этап {token!r}. Доступные значения: {valid}.")
        selected.add(canonical)

    if not selected:
        raise ValueError("Не выбран ни один этап.")
    return [stage for stage in STAGE_ORDER if stage in selected]


def check_dependencies(stages: Sequence[str]) -> list[str]:
    """Проверить наличие нужных пакетов для выбранных этапов до запуска."""
    required: list[str] = []
    for stage in stages:
        for pkg in STAGE_PACKAGES[stage]:
            if pkg not in required:
                required.append(pkg)
    return [pkg for pkg in required if importlib.util.find_spec(pkg) is None]


def _load_stage_runner(stage: str) -> Callable[[argparse.Namespace], int]:
    """Лениво импортировать нужный этап (не падает на optional-зависимостях других этапов)."""
    if stage == "data":
        if __package__:
            from .run_data_processing import main as data_main
        else:
            from run_data_processing import main as data_main

        def _run_data(args: argparse.Namespace) -> int:
            cli_args: list[str] = []
            if args.data:
                cli_args.extend(["--data", str(Path(args.data).resolve())])
            if args.skip_figures:
                cli_args.append("--skip-figures")
            return int(data_main(cli_args) or 0)

        return _run_data

    if stage == "ml":
        if __package__:
            from .run_ml_engineer import main as ml_main
        else:
            from run_ml_engineer import main as ml_main

        return lambda _args: int(ml_main() or 0)

    if __package__:
        from .run_data_analysis import main as analysis_main
    else:
        from run_data_analysis import main as analysis_main

    return lambda _args: int(analysis_main() or 0)


def _banner(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def _print_artifact_summary(root: Path) -> None:
    """Показать итоговый список артефактов в figures/, results/ и models/."""
    _banner("ИТОГОВЫЕ АРТЕФАКТЫ")
    for folder_name in ("figures", "results", "models"):
        folder = root / folder_name
        if not folder.is_dir():
            continue
        files = sorted(
            f for f in folder.iterdir() if f.is_file() and f.name != ".gitkeep"
        )
        print(f"{folder_name}/ ({len(files)} файлов):")
        for f in files:
            size_kb = f.stat().st_size / 1024.0
            print(f"  - {f.name} ({size_kb:.1f} КБ)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Единый запуск пайплайна ЛР № 6 (этапы 0–5)."
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Какие этапы запустить: all (по умолчанию) или через запятую data/0-2, ml/3-4, analysis/5.",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Путь к taxi_data.csv (по умолчанию ищется в data/taxi_data.csv).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Не пересоздавать графики EDA на этапах 0–2.",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="После выполнения этапов запустить pytest -q.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        stages = parse_stages(args.stages)
    except ValueError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2

    missing_packages = check_dependencies(stages)
    if missing_packages:
        print(
            f"Ошибка: в текущем Python ({sys.executable}) не установлены пакеты: "
            f"{', '.join(missing_packages)}.\n"
            "Запустите скрипт через проектное окружение .venv:\n"
            "    .\\.venv\\Scripts\\python.exe src/run_pipeline.py\n"
            "или установите зависимости:\n"
            "    pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    prev_env = os.environ.get("TAXI_DATA_PATH")
    try:
        if args.data:
            data_path = Path(args.data).expanduser().resolve()
            if not data_path.is_file():
                print(f"Ошибка: файл данных не найден: {data_path}", file=sys.stderr)
                return 1
            os.environ["TAXI_DATA_PATH"] = str(data_path)
        else:
            data_path = resolve_data_path(ROOT)
    except FileNotFoundError as exc:
        print(
            f"Ошибка: {exc}\n"
            "Подготовьте файл командой:\n"
            "    python src/download_data.py --variant V2 --source <путь_к_taxi_data.csv>",
            file=sys.stderr,
        )
        return 1

    print(f"Python:   {sys.executable}")
    print(f"Датасет:  {data_path}")
    print(f"Этапы:    {', '.join(stages)}")

    total_start = time.perf_counter()
    timings: list[tuple[str, float]] = []

    try:
        for stage in stages:
            _banner(STAGE_LABELS[stage])
            stage_start = time.perf_counter()
            runner = _load_stage_runner(stage)
            exit_code = runner(args)
            elapsed = time.perf_counter() - stage_start
            timings.append((stage, elapsed))
            if exit_code != 0:
                print(
                    f"\nОшибка на этапе '{stage}' (код выхода {exit_code}). Выполнение остановлено.",
                    file=sys.stderr,
                )
                return exit_code
            print(f"\n[OK] Этап '{stage}' завершён за {elapsed:.1f} с.")

        if args.run_tests:
            _banner("ТЕСТЫ (pytest)")
            test_start = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q"],
                cwd=ROOT,
                check=False,
            )
            test_elapsed = time.perf_counter() - test_start
            timings.append(("pytest", test_elapsed))
            if proc.returncode != 0:
                print(f"\nТесты завершились с ошибкой (код {proc.returncode}).", file=sys.stderr)
                return proc.returncode
            print(f"[OK] Тесты пройдены за {test_elapsed:.1f} с.")
    except Exception as exc:
        print(f"\nОшибка выполнения пайплайна: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if prev_env is None:
            os.environ.pop("TAXI_DATA_PATH", None)
        else:
            os.environ["TAXI_DATA_PATH"] = prev_env

    total_elapsed = time.perf_counter() - total_start
    _print_artifact_summary(ROOT)
    print("\nВремя выполнения:")
    for name, sec in timings:
        print(f"  - {name:<10} {sec:6.1f} с")
    print(f"  - {'всего':<10} {total_elapsed:6.1f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
