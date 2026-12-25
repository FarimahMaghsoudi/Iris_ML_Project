
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

# 1. Load the labeled dataset
df = pd.read_csv("data/iris_labeled.csv")

# 2. Separate features and target
X = df.drop(columns=["iris"])
y = df["iris"]

# 3. Create the decision tree model
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=2,
    random_state=42
)

# 4. Train the model
model.fit(X, y)

# 5. Display the tree rules
print("Decision Tree Rules:")
print(export_text(model, feature_names=list(X.columns)))

# 6. Display model information
print("Number of nodes:", model.tree_.node_count)
print("Number of leaves:", model.get_n_leaves())
print("Tree depth:", model.get_depth())
print("Training accuracy:", model.score(X, y))
