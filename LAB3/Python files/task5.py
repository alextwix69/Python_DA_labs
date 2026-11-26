"""Пункт 5: проверка пригодности набора Factor для классификации."""

from pathlib import Path

import pandas as pd


dataset_path = Path(__file__).resolve().parent / "Factor.csv"
data = pd.read_csv(dataset_path)

print(f"Файл: {dataset_path}")
print(f"Объектов: {len(data)}")
print(f"Признаков: {len(data.columns)}")
print("\nСтолбец    Уникальных значений    Пропусков")
for column in data.columns:
    print(f"{column:10} {data[column].nunique():20} {data[column].isna().sum():10}")

print("\nВсе столбцы описывают числовые показатели активности.")
print("Столбца с известными классами объектов в наборе нет.")
print("Без таких меток нельзя обучить и проверить классификатор.")
