
import pandas as pd

# Load the dataset
df = pd.read_csv("data/iris.csv")

# Dataset information
print("Dataset shape:", df.shape)

print("\nFeature names:")
print(df.columns.tolist())

print("\nFirst five samples:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())
