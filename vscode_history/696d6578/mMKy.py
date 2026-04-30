import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # <-- ADD THIS
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("tree_age_height_cleaned_dataset.csv")

# Select variables
x = df["Tree_Age_Years"].values
y = df["Tree_Height_Meters"].values

n = len(x)

# Scatter plot of dataset
plt.scatter(x, y)
plt.xlabel("Tree Age (Years)")
plt.ylabel("Tree Height (Meters)")
plt.title("Tree Age vs Tree Height")
plt.show()

# Mean values
mean_x = np.mean(x)
mean_y = np.mean(y)

print("Mean of X:", mean_x)
print("Mean of Y:", mean_y)

# Parameters for Gradient Descent
alpha = 0.01
epochs = 420

# Initialize slope and intercept
m = 0
b = 0

# Gradient Descent Loop
for i in range(epochs):

    y_pred = m * x + b

    dm = (-2/n) * np.sum(x * (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)

    m = m - alpha * dm
    b = b - alpha * db

# Final parameters
print("Final Slope (m):", m)
print("Final Intercept (b):", b)

# Predicted values
y_pred = m * x + b

# Plot regression line
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x, y_pred, color="green", label="Gradient Descent Line")

plt.xlabel("Tree Age (Years)")
plt.ylabel("Tree Height (Meters)")
plt.title("Linear Regression using Gradient Descent")

plt.legend()
plt.show()