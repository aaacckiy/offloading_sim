"""
Структуроване логування прогонів (Етап 5, крок 5.2 плану): один рядок на
(seed, algorithm) комбінацію, придатний для статистичної обробки Етапу 7
(pandas.read_csv напряму).
"""

import csv
import dataclasses
from pathlib import Path
from typing import List

from .runner import RunRecord

FIELDNAMES = [f.name for f in dataclasses.fields(RunRecord)]


def append_records(records: List[RunRecord], path: str) -> None:
    """Дописує records у CSV за шляхом path; створює файл із заголовком, якщо його ще нема."""
    file_path = Path(path)
    file_exists = file_path.exists() and file_path.stat().st_size > 0

    with open(file_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        for record in records:
            writer.writerow(dataclasses.asdict(record))


def load_records(path: str) -> List[dict]:
    """Читає CSV назад як список dict (значення - рядки; конвертація типів - відповідальність споживача, напр. pandas.read_csv з dtype)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
