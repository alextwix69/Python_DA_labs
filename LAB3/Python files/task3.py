"""Пункт 3: подбор параметров классификаторов Iris через GridSearchCV."""

import json
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


script_dir = Path(__file__).resolve().parent
iris = load_iris()
train_indices, test_indices = train_test_split(
    list(range(len(iris.target))),
    test_size=0.2,
    stratify=iris.target,
    random_state=42,
)
X_train = iris.data[train_indices]
y_train = iris.target[train_indices]
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "GaussianNB": GaussianNB(),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
}
parameter_grids = {
    "GaussianNB": {
        "var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5],
    },
    "DecisionTree": {
        "criterion": ["gini", "entropy"],
        "max_depth": [2, 3, 4, None],
        "min_samples_leaf": [1, 2, 4],
    },
    "KNN": {
        "kneighborsclassifier__n_neighbors": [3, 5, 7, 9],
        "kneighborsclassifier__weights": ["uniform", "distance"],
        "kneighborsclassifier__p": [1, 2],
    },
}

results = {"test_indices": test_indices, "models": {}}
for name, model in models.items():
    default_scores = cross_val_score(model, X_train, y_train, cv=folds, scoring="f1_macro")
    search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grids[name],
        scoring="f1_macro",
        cv=folds,
    )
    search.fit(X_train, y_train)

    results["models"][name] = {
        "default_cv_f1_macro": float(default_scores.mean()),
        "best_cv_f1_macro": float(search.best_score_),
        "best_params": search.best_params_,
        "checked_combinations": len(search.cv_results_["params"]),
    }
    print(f"{name}: проверено {len(search.cv_results_['params'])} комбинаций")
    print(f"  F1 macro до настройки: {default_scores.mean():.3f}")
    print(f"  Лучший F1 macro при кросс-валидации: {search.best_score_:.3f}")
    print(f"  Лучшие параметры: {search.best_params_}")

with (script_dir / "task3_results.json").open("w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)

print(f"Результаты сохранены в {script_dir / 'task3_results.json'}")
