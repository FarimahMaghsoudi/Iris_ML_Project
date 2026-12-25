
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# 1. Project paths
project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data"
output_dir = project_dir / "task2_clustering" / "outputs"
output_dir.mkdir(exist_ok=True)

# 2. Load standardized data
X = pd.read_csv(data_dir / "iris_scaled.csv")

# 3. Create DBSCAN model
model = DBSCAN(
    eps=0.7,
    min_samples=5,
    metric="euclidean"
)

# 4. Run clustering
labels = model.fit_predict(X)

# 5. Count clusters and noise
n_clusters = len(set(labels) - {-1})
n_noise = (labels == -1).sum()

print("Number of clusters:", n_clusters)
print("Number of noise points:", n_noise)

print("\nCluster sizes:")
print(pd.Series(labels).value_counts().sort_index())

# 6. Silhouette score (excluding noise)
mask = labels != -1

if 2 <= n_clusters < mask.sum():
    score = silhouette_score(X[mask], labels[mask])
    print("\nSilhouette Score:", round(score, 3))
else:
    print("\nSilhouette Score: Not available")

# 7. Save results
results = X.copy()
results["cluster"] = labels
results.to_csv(output_dir / "dbscan_results.csv", index=False)

# 8. Plot clusters
plt.figure(figsize=(8, 6))

for cluster_id in sorted(set(labels)):
    cluster_data = X[labels == cluster_id]

    plt.scatter(
        cluster_data["petal length"],
        cluster_data["petal width"],
        label=f"Cluster {cluster_id}" if cluster_id != -1 else "Noise",
        marker="x" if cluster_id == -1 else "o",
        alpha=0.8
    )

plt.xlabel("Standardized Petal Length")
plt.ylabel("Standardized Petal Width")
plt.title("DBSCAN Clustering - Iris")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    output_dir / "dbscan_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nDBSCAN results saved successfully!")
