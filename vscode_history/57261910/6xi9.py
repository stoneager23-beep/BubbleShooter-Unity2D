import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================
# STEP 1: LOAD DATASET
# ============================================
df = pd.read_csv('clothing_store_clean.csv')
print("Shape:", df.shape)
print(df.head())

# ============================================
# STEP 2: DATA CLEANING
# ============================================
df = df.drop_duplicates()
df = df.fillna(df.mean())
print("Missing Values:", df.isnull().sum().sum())

# ============================================
# STEP 3: VISUALIZE CLEANING - Scatter Plot
# ============================================
plt.figure(figsize=(8, 5))
plt.scatter(df['Store_Size_sqft'], df['Revenue'], color='blue')
plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Store Size vs Revenue (Clean Data)')
plt.show()

# ============================================
# STEP 4: FEATURES AND TARGET
# ============================================
X = df[['Store_Size_sqft', 'Advertising_Spend', 'Footfall_per_day', 'Items_Sold', 'Discount_percent']]
y = df['Revenue']

print("X shape:", X.shape)
print("y shape:", y.shape)

# ============================================
# STEP 5: TRAIN TEST SPLIT
# ============================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Train samples:", len(X_train))
print("Test samples :", len(X_test))

# ============================================
# STEP 6: TRAIN LINEAR REGRESSION MODEL
# ============================================
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained!")

# ============================================
# STEP 7: GRADIENT DESCENT
# ============================================

# Normalize data for gradient descent
X_train_arr = X_train.values
y_train_arr = y_train.values

# Normalize
X_mean = X_train_arr.mean(axis=0)
X_std  = X_train_arr.std(axis=0)
X_norm = (X_train_arr - X_mean) / X_std

y_mean = y_train_arr.mean()
y_std  = y_train_arr.std()
y_norm = (y_train_arr - y_mean) / y_std

# Initialize parameters
learning_rate = 0.01
iterations    = 1000
m             = len(y_norm)
theta         = np.zeros(X_norm.shape[1])
bias          = 0
cost_history  = []

# Gradient Descent Loop
for i in range(iterations):
    y_hat = X_norm.dot(theta) + bias

    # Cost (MSE)
    cost = (1/m) * np.sum((y_hat - y_norm) ** 2)
    cost_history.append(cost)

    # Gradients
    d_theta = (1/m) * X_norm.T.dot(y_hat - y_norm)
    d_bias  = (1/m) * np.sum(y_hat - y_norm)

    # Update parameters
    theta = theta - learning_rate * d_theta
    bias  = bias  - learning_rate * d_bias

print("Final Cost after Gradient Descent:", round(cost_history[-1], 6))

# Visualize Cost vs Iterations
plt.figure(figsize=(8, 5))
plt.plot(range(iterations), cost_history, color='blue')
plt.xlabel('Iterations')
plt.ylabel('Cost (MSE)')
plt.title('Cost vs Iterations (Gradient Descent)')
plt.show()

# ============================================
# STEP 8: PREDICT
# ============================================
y_pred = model.predict(X_test)
print("Predictions (first 10):")
for i in range(10):
    print("Actual:", round(y_test.values[i], 2), "  Predicted:", round(y_pred[i], 2))
# ============================================
# STEP 9: EVALUATION METRICS
# ============================================
mae   = mean_absolute_error(y_test, y_pred)
mse   = mean_squared_error(y_test, y_pred)
rmse  = np.sqrt(mse)
r2    = r2_score(y_test, y_pred)
n     = len(y_test)
p     = X_test.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("MAE   :", round(mae, 2))
print("MSE   :", round(mse, 2))
print("RMSE  :", round(rmse, 2))
print("R2    :", round(r2, 4))
print("Adj R2:", round(adj_r2, 4))

# ============================================
# STEP 10a: TRAINING DATASET PLOT
# ============================================
plt.figure(figsize=(8, 5))
plt.scatter(X_train['Store_Size_sqft'], y_train, color='blue')
plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Training Dataset')
plt.show()

# ============================================
# STEP 10b: TESTING DATASET PLOT
# ============================================
plt.figure(figsize=(8, 5))
plt.scatter(X_test['Store_Size_sqft'], y_test, color='green')
plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Testing Dataset')
plt.show()

# ============================================
# STEP 10c: ACTUAL VS PREDICTED PLOT
# ============================================
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_test, color='blue', label='Actual')
plt.scatter(y_test, y_pred, color='red', label='Predicted')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='green', linewidth=2, label='Regression Line')
plt.xlabel('Actual Revenue')
plt.ylabel('Predicted Revenue')
plt.title('Actual vs Predicted Revenue')
plt.legend()
plt.show()