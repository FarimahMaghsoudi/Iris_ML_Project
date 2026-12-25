
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load dataset
df = pd.read_csv("data/iris_labeled.csv")

X = df.drop(columns=["iris"])
y = df["iris"]

# Train the same decision tree
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=2,
    random_state=42
)

model.fit(X, y)

# Plot the decision tree
plt.figure(figsize=(14, 7))

plot_tree(
    model,
    feature_names=X.columns.tolist(),
    class_names=model.classes_.tolist(),
    filled=True,
    rounded=True,
    fontsize=11
)

plt.title("Iris Decision Tree - Entropy, Max Depth = 2")

# Save the figure
output_dir = Path("task1_decision_tree/figures")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Decision tree figure saved successfully!")
