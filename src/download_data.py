# -*- coding: utf-8 -*-
"""Подготовка локальной копии датасета варианта 2 (taxi_data.csv).

Публичной ссылки на скачивание у учебного датасета нет: файл прилагается к
лабораторной работе № 6 в СДО. Скрипт копирует полученный файл в
``data/taxi_data.csv`` (папка ``data/`` не коммитится в git), проверяет
структуру и контрольную сумму. Если файл уже лежит в ``data/`` или рядом с
репозиторием, его нужно просто передать параметром ``--source``.

Примеры:
    python src/download_data.py --variant V2
    python src/download_data.py --variant V2 --source ../taxi_data.csv
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "taxi_data.csv"

EXPECTED_COLUMNS = [
    "id_order",
    "order_time",
    "offer_time",
    "assign_time",
    "arrive_time",
    "trip_time",
    "flag_trip",
    "city",
    "lat",
    "long",
]
EXPECTED_ROWS = 5969
EXPECTED_SHA256 = "e61628f67b5e1d05f2921a92ee01c21f8178362e938b33c5ebc29643bafc48a0"
SUPPORTED_VARIANTS = {"V2", "2"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_source(explicit: str | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.extend(
        [
            DEST,
            ROOT.parent / "taxi_data.csv",
            ROOT / "taxi_data.csv",
            Path.cwd() / "taxi_data.csv",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def validate(path: Path) -> None:
    frame = pd.read_csv(path)
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise SystemExit(
            "Ошибка: набор колонок не совпадает с ожидаемым.\n"
            f"Ожидалось: {EXPECTED_COLUMNS}\nПолучено: {list(frame.columns)}"
        )
    if len(frame) != EXPECTED_ROWS:
        print(
            f"Предупреждение: строк {len(frame)}, ожидалось {EXPECTED_ROWS}. "
            "Проверьте версию файла."
        )
    digest = sha256_file(path)
    if digest != EXPECTED_SHA256:
        print(
            "Предупреждение: SHA-256 файла отличается от эталонного.\n"
            f"  получено:  {digest}\n  ожидалось: {EXPECTED_SHA256}"
        )
    else:
        print(f"SHA-256 совпадает: {digest}")
    print(f"Структура: {frame.shape[0]} строк, {frame.shape[1]} колонок")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        default="V2",
        help="Вариант задания; для этого репозитория поддерживается V2.",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Путь к полученному taxi_data.csv (по умолчанию ищется рядом с репозиторием).",
    )
    args = parser.parse_args()

    variant = args.variant.strip().upper()
    if variant not in SUPPORTED_VARIANTS:
        print(
            f"Вариант {args.variant!r} не поддерживается: репозиторий настроен на вариант 2 (V2).",
            file=sys.stderr,
        )
        return 2

    source = find_source(args.source)
    if source is None:
        print(
            "Файл taxi_data.csv не найден.\n"
            "Набор прилагается к лабораторной работе № 6 в СДО и не публикуется в открытом доступе.\n"
            "Скачайте его из СДО и выполните:\n"
            "    python src/download_data.py --variant V2 --source <путь_к_taxi_data.csv>",
            file=sys.stderr,
        )
        return 1

    DEST.parent.mkdir(parents=True, exist_ok=True)
    if source != DEST.resolve():
        shutil.copy2(source, DEST)
        print(f"Файл скопирован: {source} -> {DEST}")
    else:
        print(f"Файл уже находится в data/: {DEST}")

    validate(DEST)
    print("Датасет готов. В git он не попадёт: data/* исключена в .gitignore.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
