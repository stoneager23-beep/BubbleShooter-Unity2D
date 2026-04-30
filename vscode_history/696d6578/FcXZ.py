import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("tree_age_height_cleaned_dataset.csv")
x = df["Tree_Age_Years"].values.astype(float)
y = df["Tree_Height_Meters"].values.astype(float)
n = len(x)

# ── Step 1: Scatter Plot ──────────────────────────────────────────
plt.scatter(x, y, color="blue", label="Actual Data")
plt.xlabel("Tree Age (Years)")
plt.ylabel("Tree Height (Meters)")
plt.title("Tree Age vs Tree Height")
plt.legend()
plt.show()

# ── Step 3: Mean Values ───────────────────────────────────────────
mean_x = np.mean(x)
mean_y = np.mean(y)
print("Mean of X:", mean_x)
print("Mean of Y:", mean_y)

# ── Step 3e: Parameters ───────────────────────────────────────────
alpha  = 0.01
epochs = 42 * 10     # roll_number * 10 = 420

# Normalize x so alpha=0.01 works without overflow
x_norm = (x - np.mean(x)) / np.std(x)

# ── Step 3c & 3d: Initialize m and b ─────────────────────────────
m = 0
b = 0

# ── Step 4: Gradient Descent Loop ────────────────────────────────
for i in range(epochs):
    y_pred = m * x_norm + b
    dm     = (-2/n) * np.sum(x_norm * (y - y_pred))   # slope gradient
    db     = (-2/n) * np.sum(y - y_pred)               # intercept gradient
    m      = m - alpha * dm                             # update slope
    b      = b - alpha * db                             # update intercept

print("Final Slope (m)    :", m)
print("Final Intercept (b):", b)

# ── Step 5: Regression Line on Scatter ───────────────────────────
y_pred_final = m * x_norm + b
sorted_idx   = np.argsort(x)

plt.scatter(x, y, color="blue", label="Actual Data", zorder=2)
plt.plot(x[sorted_idx], y_pred_final[sorted_idx], color="green",
         linewidth=2, label="Gradient Descent Line", zorder=3)
plt.xlabel("Tree Age (Years)")
plt.ylabel("Tree Height (Meters)")
plt.title("Linear Regression using Gradient Descent")
plt.legend()
plt.show()