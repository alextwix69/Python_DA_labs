"""Пункт 1: снижение размерности набора Iris методами PCA и t-SNE."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


report_dir = Path(__file__).resolve().parent.parent / "Report files"
report_dir.mkdir(exist_ok=True)

iris = load_iris()
features = StandardScaler().fit_transform(iris.data)
class_names = iris.target_names
colors = ["#1cc693", "#d95f02", "#7570b3"]

# PCA сохраняет направления с наибольшим разбросом данных.
pca = PCA(n_components=2)
pca_points = pca.fit_transform(features)

plt.figure(figsize=(8, 6))
for class_number, class_name in enumerate(class_names):
    points = pca_points[iris.target == class_number]
    plt.scatter(
        points[:, 0],
        points[:, 1],
        label=class_name,
        color=colors[class_number],
        alpha=0.8,
    )

plt.title("Iris: проекция PCA")
plt.xlabel(f"Первая компонента ({pca.explained_variance_ratio_[0]:.1%} дисперсии)")
plt.ylabel(f"Вторая компонента ({pca.explained_variance_ratio_[1]:.1%} дисперсии)")
plt.grid(alpha=0.25)
plt.legend(title="Класс")
plt.tight_layout()
plt.savefig(report_dir / "task1_pca.png", dpi=160)
plt.close()

# t-SNE размещает похожие объекты рядом на двумерной плоскости.
tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca")
tsne_points = tsne.fit_transform(features)

plt.figure(figsize=(8, 6))
for class_number, class_name in enumerate(class_names):
    points = tsne_points[iris.target == class_number]
    plt.scatter(
        points[:, 0],
        points[:, 1],
        label=class_name,
        color=colors[class_number],
        alpha=0.8,
    )

plt.title("Iris: проекция t-SNE")
plt.xlabel("Ось t-SNE 1")
plt.ylabel("Ось t-SNE 2")
plt.grid(alpha=0.25)
plt.legend(title="Класс")
plt.tight_layout()
plt.savefig(report_dir / "task1_tsne.png", dpi=160)
plt.close()

explained_variance = pca.explained_variance_ratio_.sum()
print(f"Две компоненты PCA объясняют {explained_variance:.1%} дисперсии.")
print(f"Графики сохранены в {report_dir}")
