
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import silhouette_score

# 1. Project paths
project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data"
output_dir = project_dir / "task2_clustering" / "outputs"
output_dir.mkdir(exist_ok=True)

# 2. Load standardized Iris data
X = pd.read_csv(data_dir / "iris_scaled.csv")

# 3. Perform Single Linkage clustering
Z = linkage(
    X,
    method="single",
    metric="euclidean"
)

# 4. Extract up to 3 clusters
labels = fcluster(
    Z,
    t=3,
    criterion="maxclust"
)

# 5. Evaluate clustering
n_clusters = len(set(labels))

print("Number of clusters:", n_clusters)

print("\nCluster sizes:")
print(pd.Series(labels).value_counts().sort_index())

if 2 <= n_clusters < len(X):
    score = silhouette_score(X, labels)
    print("\nSilhouette Score:", round(score, 3))
else:
    print("\nSilhouette Score: Not available")

# 6. Save clustering results
results = X.copy()
results["cluster"] = labels
results.to_csv(
    output_dir / "single_linkage_results.csv",
    index=False
)

# 7. Draw Dendrogram
plt.figure(figsize=(12, 6))

dendrogram(
    Z,
    no_labels=True
)

plt.title("Hierarchical Clustering - Single Linkage")
plt.xlabel("Samples")
plt.ylabel("Euclidean Distance")

plt.savefig(
    output_dir / "single_linkage_dendrogram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 8. Visualize clusters
plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    X["petal length"],
    X["petal width"],
    c=labels,
    cmap="viridis",
    alpha=0.8
)

plt.xlabel("Standardized Petal Length")
plt.ylabel("Standardized Petal Width")
plt.title("Single Linkage Clustering")
plt.colorbar(scatter, label="Cluster")
plt.grid(alpha=0.3)

plt.savefig(
    output_dir / "single_linkage_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSingle Linkage results saved successfully!")
