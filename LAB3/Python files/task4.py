"""Пункт 4: сравнение исходных и настроенных классификаторов Iris."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


script_dir = Path(__file__).resolve().parent
report_dir = script_dir.parent / "Report files"
report_dir.mkdir(exist_ok=True)

with (script_dir / "task2_results.json").open(encoding="utf-8") as file:
    default_results = json.load(file)
with (script_dir / "task3_results.json").open(encoding="utf-8") as file:
    tuned_parameters = json.load(file)

iris = load_iris()
train_indices, test_indices = train_test_split(
    list(range(len(iris.target))),
    test_size=0.2,
    stratify=iris.target,
    random_state=42,
)
if test_indices != default_results["test_indices"] or test_indices != tuned_parameters["test_indices"]:
    raise ValueError("Для пунктов 2, 3 и 4 должны использоваться одни тестовые объекты.")

X_train = iris.data[train_indices]
X_test = iris.data[test_indices]
y_train = iris.target[train_indices]
y_test = iris.target[test_indices]

models = {
    "GaussianNB": GaussianNB(),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
}
colors = ["#1b9e77", "#d95f02", "#7570b3"]

# Одна и та же проекция тестовой выборки используется на всех рисунках.
plot_scaler = StandardScaler().fit(X_train)
plot_pca = PCA(n_components=2).fit(plot_scaler.transform(X_train))
test_points = plot_pca.transform(plot_scaler.transform(X_test))

results = {"test_indices": test_indices, "models": {}}
print("Модель           Вариант      Accuracy  Precision  Recall  F1 macro")

for name, model in models.items():
    old_predictions = np.asarray(default_results["models"][name]["predictions"])
    best_params = tuned_parameters["models"][name]["best_params"]
    model.set_params(**best_params)
    model.fit(X_train, y_train)
    new_predictions = model.predict(X_test)

    results["models"][name] = {}
    for variant, predictions in [("default", old_predictions), ("tuned", new_predictions)]:
        metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_macro": float(precision_score(y_test, predictions, average="macro")),
            "recall_macro": float(recall_score(y_test, predictions, average="macro")),
            "f1_macro": float(f1_score(y_test, predictions, average="macro")),
            "predictions": predictions.tolist(),
        }
        results["models"][name][variant] = metrics
        print(
            f"{name:16} {variant:12} {metrics['accuracy']:.3f}"
            f"     {metrics['precision_macro']:.3f}"
            f"      {metrics['recall_macro']:.3f}   {metrics['f1_macro']:.3f}"
        )

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for axis, labels, title in zip(
        axes,
        [y_test, old_predictions, new_predictions],
        ["Исходные метки", "До настройки (пункт 2)", "После настройки"],
    ):
        for class_number, class_name in enumerate(iris.target_names):
            points = test_points[labels == class_number]
            axis.scatter(
                points[:, 0],
                points[:, 1],
                label=class_name,
                color=colors[class_number],
                s=55,
            )
        axis.set_title(title)
        axis.set_xlabel("Первая компонента PCA")
        axis.set_ylabel("Вторая компонента PCA")
        axis.grid(alpha=0.25)

    axes[0].legend(title="Класс")
    figure.suptitle(f"Iris: {name}, сравнение на тестовой выборке")
    figure.tight_layout()
    figure.savefig(report_dir / f"task4_{name.lower()}.png", dpi=160)
    plt.close(figure)

with (script_dir / "task4_results.json").open("w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)

print(f"Графики сохранены в {report_dir}")
