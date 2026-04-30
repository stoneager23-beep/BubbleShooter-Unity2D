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
#--------------------------
# Linear Regression Part
#---------------------------
x = df["Tree_Age_Years"]
y = df["Tree_Height_Meters"]

# Scatter plot
plt.scatter(x, y)
plt.xlabel("Tree Age")
plt.ylabel("Tree Height")
plt.title("Tree Age vs Height")
plt.show()

# Mean values
mean_x = x.mean()
mean_y = y.mean()

print("Mean X:", mean_x)
print("Mean Y:", mean_y)

# Calculate slope and intercept
m = ((x - mean_x) * (y - mean_y)).sum() / ((x - mean_x)**2).sum()
b = mean_y - m * mean_x

print("Slope:", m)
print("Intercept:", b)

# Regression equation
print("Regression equation: y =", m, "* x +", b)

# Predicted values
y_pred = m * x + b

# Plot regression line
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x, y_pred, color="red", label="Regression Line")

plt.xlabel("Tree Age")
plt.ylabel("Tree Height")
plt.title("Linear Regression Model")

plt.legend()
plt.show()

