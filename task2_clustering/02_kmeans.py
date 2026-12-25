
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Define paths
project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data"
output_dir = project_dir / "task2_clustering" / "outputs"
output_dir.mkdir(exist_ok=True)

# 2. Load standardized data
X = pd.read_csv(data_dir / "iris_scaled.csv")

# 3. Create K-Means model
model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# 4. Train and assign clusters
labels = model.fit_predict(X)

# 5. Evaluate clustering
print("Cluster sizes:")
print(pd.Series(labels).value_counts().sort_index())

print("\nInertia:", round(model.inertia_, 3))
print("Silhouette Score:", round(silhouette_score(X, labels), 3))

# 6. Save clustering results
results = X.copy()
results["cluster"] = labels
results.to_csv(output_dir / "kmeans_results.csv", index=False)

# 7. Visualize clusters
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
plt.title("K-Means Clustering - Iris (K=3)")
plt.colorbar(scatter, label="Cluster")
plt.grid(alpha=0.3)

plt.savefig(
    output_dir / "kmeans_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nK-Means results saved successfully!")
