import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("tree_age_height_bad_dataset.csv")

print(df.head())

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Data types
print("\nData types:")
print(df.dtypes)

# Convert to numeric
df["Tree_Age_Years"] = pd.to_numeric(df["Tree_Age_Years"], errors="coerce")
df["Tree_Height_Meters"] = pd.to_numeric(df["Tree_Height_Meters"], errors="coerce")

# Statistics
print("\nDataset statistics:")
print(df.describe())

# Check duplicates
print("\nDuplicate rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Remove missing values
df = df.dropna()

# Save cleaned dataset
df.to_csv("tree_age_height_cleaned_dataset.csv", index=False)

print("\nClean dataset saved.")