"""Пункт 2: классификация Iris с параметрами по умолчанию."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


script_dir = Path(__file__).resolve().parent
report_dir = script_dir.parent / "Report files"
report_dir.mkdir(exist_ok=True)

iris = load_iris()
train_indices, test_indices = train_test_split(
    list(range(len(iris.target))),
    test_size=0.2,
    stratify=iris.target,
    random_state=42,
)
X_train = iris.data[train_indices]
X_test = iris.data[test_indices]
y_train = iris.target[train_indices]
y_test = iris.target[test_indices]

models = {
    "GaussianNB": GaussianNB(),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
colors = ["#1b9e77", "#d95f02", "#7570b3"]

# PCA нужна только для рисунков. Модели обучаются на всех четырёх признаках.
plot_scaler = StandardScaler().fit(X_train)
plot_pca = PCA(n_components=2).fit(plot_scaler.transform(X_train))
test_points = plot_pca.transform(plot_scaler.transform(X_test))

results = {"test_indices": test_indices, "models": {}}
print("Модель           CV accuracy   Accuracy  Precision  Recall  F1 macro")

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro")),
        "recall_macro": float(recall_score(y_test, predictions, average="macro")),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "predictions": predictions.tolist(),
    }
    results["models"][name] = metrics

    print(
        f"{name:16} {metrics['cv_accuracy_mean']:.3f} ± {metrics['cv_accuracy_std']:.3f}"
        f"  {metrics['accuracy']:.3f}     {metrics['precision_macro']:.3f}"
        f"      {metrics['recall_macro']:.3f}   {metrics['f1_macro']:.3f}"
    )

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, labels, title in zip(
        axes,
        [y_test, predictions],
        ["Исходные метки", "Метки после классификации"],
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
    figure.suptitle(f"Iris: {name}, тестовая выборка")
    figure.tight_layout()
    figure.savefig(report_dir / f"task2_{name.lower()}.png", dpi=160)
    plt.close(figure)

with (script_dir / "task2_results.json").open("w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)

print(f"Графики сохранены в {report_dir}")
