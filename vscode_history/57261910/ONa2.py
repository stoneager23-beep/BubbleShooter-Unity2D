# Step 1: Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Step 2: Load dataset
df = pd.read_csv('clothing_store_clean.csv')

print("Before Cleaning:")
print(df.info())


# =========================
# Step 3: Data Cleaning
# =========================

# Remove duplicates
df = df.drop_duplicates()

# Check missing values
print("\nMissing Values:\n", df.isnull().sum())

# (Optional) fill missing if any
df = df.fillna(df.mean())

print("\nAfter Cleaning:")
print(df.info())


# =========================
# Step 4: Visualization
# =========================

plt.figure(figsize=(8,5))
plt.scatter(df['Departure_Delay_Minutes'], df['Arrival_Delay_Minutes'])
plt.xlabel('Departure Delay')
plt.ylabel('Arrival Delay')
plt.title('Departure vs Arrival Delay')
plt.show()


# =========================
# Step 5: Features & Target
# =========================
X = df[['Departure_Delay_Minutes']]
y = df['Arrival_Delay_Minutes']


# =========================
# Step 6: Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# =========================
# Step 7: Model Training
# =========================
model = LinearRegression()
model.fit(X_train, y_train)


# =========================
# Step 8: Prediction
# =========================
y_pred = model.predict(X_test)


# =========================
# Step 9: Evaluation
# =========================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

n = len(y_test)
p = X_test.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("\nMAE:", mae)
print("MSE:", mse)
print("R2:", r2)
print("Adjusted R2:", adj_r2)


# =========================
# Step 10: Highlight Matching Points
# =========================

# Convert to arrays
y_test_arr = y_test.values
y_pred_arr = y_pred

# Threshold for "same" (approx match)
threshold = 5

same_points = np.abs(y_test_arr - y_pred_arr) <= threshold
diff_points = np.abs(y_test_arr - y_pred_arr) > threshold


# =========================
# Step 11: Graph
# =========================
plt.figure(figsize=(8,5))

# Different points
plt.scatter(X_test[diff_points], y_test_arr[diff_points], label="Actual (Different)")

# Matching points (highlighted)
plt.scatter(X_test[same_points], y_test_arr[same_points], label="Matched Points", marker='o')

# Regression line
plt.plot(X_test, y_pred, linewidth=2, label="Prediction Line")

plt.xlabel('Departure Delay')
plt.ylabel('Arrival Delay')
plt.title('Actual vs Predicted (Highlighted)')
plt.legend()
plt.show()