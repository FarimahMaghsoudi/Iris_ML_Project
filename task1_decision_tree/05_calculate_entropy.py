
import pandas as pd
from math import log2

# Load dataset
df = pd.read_csv("data/iris_labeled.csv")

# Entropy calculation
def entropy(labels):
    probabilities = labels.value_counts(normalize=True)
    return -sum(p * log2(p) for p in probabilities)

# Root node
H_before = entropy(df["iris"])

# First split: Petal Length <= 2.45
left = df[df["petal length"] <= 2.45]
right = df[df["petal length"] > 2.45]

# Calculate entropy of children
H_left = entropy(left["iris"])
H_right = entropy(right["iris"])

# Weighted entropy after splitting
n = len(df)

H_after = (
    len(left) / n * H_left
    + len(right) / n * H_right
)

# Information Gain
IG = H_before - H_after

print(f"Entropy before: {H_before:.3f}")
print(f"Left entropy: {H_left:.3f}")
print(f"Right entropy: {H_right:.3f}")
print(f"Entropy after: {H_after:.3f}")
print(f"Information Gain: {IG:.3f}")
