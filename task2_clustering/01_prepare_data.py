
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1. Define project paths
project_dir = Path(__file__).resolve().parents[1]
data_dir = project_dir / "data"

# 2. Load unlabeled Iris dataset
df = pd.read_csv(data_dir / "iris.csv")

# 3. Explore the dataset
print("Dataset shape:", df.shape)
print("\nFeature names:", df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())

# 4. Check for missing or non-numeric values
if df.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if not all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes):
    raise ValueError("All features must be numeric.")

# 5. Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 6. Convert standardized values to a DataFrame
df_scaled = pd.DataFrame(
    X_scaled,
    columns=df.columns
)

# 7. Display results
print("\nOriginal data:")
print(df.head())

print("\nStandardized data:")
print(df_scaled.head().round(3))

print("\nMean after scaling:")
print(df_scaled.mean().round(3))

# 8. Save standardized dataset
output_path = data_dir / "iris_scaled.csv"
df_scaled.to_csv(output_path, index=False)

print("\nStandardized dataset saved successfully!")
