import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # <-- ADD THIS
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("tree_age_height_cleaned_dataset.csv")

# Select variables
x = df["Tree_Age_Years"].values.astype(float)
y = df["Tree_Height_Meters"].values.astype(float)
n = len(x)

# Normalize BOTH x and y
x_mean, x_std = np.mean(x), np.std(x)
y_mean, y_std = np.mean(y), np.std(y)

x_norm = (x - x_mean) / x_std
y_norm = (y - y_mean) / y_std

# Parameters
alpha = 0.001   # very small learning rate
epochs = 1000
m = 0.0
b = 0.0

# Gradient Descent Loop
for i in range(epochs):
    y_pred = m * x_norm + b
    error = y_pred - y_norm        # flipped sign (cleaner)
    dm = (2/n) * np.sum(error * x_norm)
    db = (2/n) * np.sum(error)
    m -= alpha * dm
    b -= alpha * db

print("Final Slope (m):", m)
print("Final Intercept (b):", b)

# De-normalize predictions back to original scale
y_pred_norm = m * x_norm + b
y_pred_actual = y_pred_norm * y_std + y_mean

# Sort by x for clean line
sorted_idx = np.argsort(x)
x_sorted = x[sorted_idx]
y_pred_sorted = y_pred_actual[sorted_idx]

# Plot
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x_sorted, y_pred_sorted, color="green", linewidth=2, label="Gradient Descent Line")
plt.xlabel("Tree Age (Years)")
plt.ylabel("Tree Height (Meters)")
plt.title("Linear Regression using Gradient Descent")
plt.legend()
plt.savefig('output.png') 
plt.show()