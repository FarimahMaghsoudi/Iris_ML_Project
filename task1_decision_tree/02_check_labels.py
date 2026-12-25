
import pandas as pd

# Load the labeled Iris dataset
df = pd.read_csv("data/iris_labeled.csv")

# Check dataset dimensions
print("Dataset shape:", df.shape)

# Display column names
print("\nColumns:")
print(df.columns.tolist())

# Display first five samples
print("\nFirst five samples:")
print(df.head())

# Count samples in each class
print("\nClass distribution:")
print(df["iris"].value_counts())