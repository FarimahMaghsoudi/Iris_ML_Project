
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# 1. Load dataset
df = pd.read_csv("data/iris_labeled.csv")

X = df.drop(columns=["iris"])
y = df["iris"]

# 2. Train decision tree
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=2,
    random_state=42
)
model.fit(X, y)

# 3. Select sample 51 (index 50)
sample = X.iloc[[50]]
actual_class = y.iloc[50]

print("Selected sample:")
print(sample.to_string(index=False))

# 4. Trace the decision path
node = 0
tree = model.tree_

print("\nDecision path:")

while tree.children_left[node] != tree.children_right[node]:
    feature_index = tree.feature[node]
    feature_name = X.columns[feature_index]
    threshold = tree.threshold[node]
    value = sample.iloc[0, feature_index]

    if value <= threshold:
        print(f"{feature_name}: {value} <= {threshold:.2f} -> Left")
        node = tree.children_left[node]
    else:
        print(f"{feature_name}: {value} > {threshold:.2f} -> Right")
        node = tree.children_right[node]

# 5. Predict the class
predicted_class = model.predict(sample)[0]

print("\nPredicted class:", predicted_class)
print("Actual class:", actual_class)
print("Correct prediction:", predicted_class == actual_class)
