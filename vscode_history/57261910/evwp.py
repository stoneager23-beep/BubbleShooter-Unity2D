import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load dataset
df = pd.read_csv("clothing_store_clean.csv")
print(df.shape)
print(df.head())

# Basic cleaning
df = df.drop_duplicates()
df = df.fillna(df.mean())

# Scatter plot
plt.scatter(df["Store_Size_sqft"], df["Revenue"])
plt.xlabel("Store Size")
plt.ylabel("Revenue")
plt.title("Store Size vs Revenue")
plt.show()


# Features and target
X = df[['Store_Size_sqft','Advertising_Spend','Footfall_per_day','Items_Sold','Discount_percent']]
y = df['Revenue']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)


# -------- Gradient Descent --------
X_arr = X_train.values
y_arr = y_train.values

X_norm = (X_arr - X_arr.mean(axis=0)) / X_arr.std(axis=0)
y_norm = (y_arr - y_arr.mean()) / y_arr.std()

lr = 0.01
iters = 1000

theta = np.zeros(X_norm.shape[1])
bias = 0
costs = []

for i in range(iters):

    y_hat = X_norm.dot(theta) + bias
    cost = (1/len(y_norm)) * np.sum((y_hat - y_norm)**2)
    costs.append(cost)

    d_theta = (1/len(y_norm)) * X_norm.T.dot(y_hat - y_norm)
    d_bias = (1/len(y_norm)) * np.sum(y_hat - y_norm)

    theta -= lr * d_theta
    bias -= lr * d_bias

print("Final Cost:", costs[-1])

plt.plot(costs)
plt.title("Cost vs Iterations")
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.show()


# Predictions
y_pred = model.predict(X_test)

print("\nSample Predictions:")
for i in range(5):
    print("Actual:", y_test.values[i], " Predicted:", y_pred[i])


# -------- Metrics --------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

n = len(y_test)
p = X_test.shape[1]

adj_r2 = 1 - (1-r2) * (n-1) / (n-p-1)

print("\nModel Performance")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2:", r2)
print("Adjusted R2:", adj_r2)


# Training data graph
plt.scatter(X_train["Store_Size_sqft"], y_train)
plt.title("Training Data")
plt.xlabel("Store Size")
plt.ylabel("Revenue")
plt.show()


# Testing data graph
plt.scatter(X_test["Store_Size_sqft"], y_test)
plt.title("Testing Data")
plt.xlabel("Store Size")
plt.ylabel("Revenue")
plt.show()


# Actual vs Predicted
plt.figure(figsize=(8,5))

# actual points
plt.scatter(y_test, y_test, color="blue", label="Actual")

# predicted points
plt.scatter(y_test, y_pred, color="red", label="Predicted")

# perfect line
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="green",
         linewidth=2,
         label="Perfect Line")

plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Actual vs Predicted Revenue")

plt.legend()
plt.show()

plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Actual vs Predicted Revenue")

plt.show()