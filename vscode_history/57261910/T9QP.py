import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# STEP 1: LOAD DATA
df = pd.read_csv('clothing_store_clean.csv')
print("Shape:", df.shape)
print(df.info())

# STEP 2: CLEANING
df = df.drop_duplicates()
df = df.fillna(df.mean())
print("Missing Values:\n", df.isnull().sum())

# STEP 3: SCATTER PLOT
plt.figure(figsize=(8, 5))
plt.scatter(df['Store_Size_sqft'], df['Revenue'], color='blue')
plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Store Size vs Revenue')
plt.show()

# STEP 4: FEATURES AND TARGET
X = df[['Store_Size_sqft', 'Advertising_Spend', 'Footfall_per_day', 'Items_Sold', 'Discount_percent']]
y = df['Revenue']

# STEP 5: TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# STEP 6: TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)

# STEP 7: PREDICT
y_pred = model.predict(X_test)

# STEP 8: METRICS
mae   = mean_absolute_error(y_test, y_pred)
mse   = mean_squared_error(y_test, y_pred)
r2    = r2_score(y_test, y_pred)
n     = len(y_test)
p     = X_test.shape[1]
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print("MAE       :", round(mae, 2))
print("MSE       :", round(mse, 2))
print("R2        :", round(r2, 4))
print("Adj R2    :", round(adj_r2, 4))

# STEP 9: HIGHLIGHT MATCHING POINTS
y_test_arr = y_test.values
threshold  = 2000

same_points = np.abs(y_test_arr - y_pred) <= threshold
diff_points = np.abs(y_test_arr - y_pred) > threshold

# STEP 10: FINAL GRAPH
plt.figure(figsize=(8, 5))

plt.scatter(y_test_arr[diff_points], y_pred[diff_points], color='blue', label='Different Points')
plt.scatter(y_test_arr[same_points], y_pred[same_points], color='red', label='Matched Points')

plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='green', linewidth=2, label='Regression Line')

plt.xlabel('Actual Revenue')
plt.ylabel('Predicted Revenue')
plt.title('Actual vs Predicted (Highlighted)')
plt.legend()
plt.show()