import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# STEP 1: LOAD DATA
df = pd.read_csv('clothing_store_clean.csv')
print("Shape:", df.shape)

# STEP 2: FEATURES AND TARGET
X = df[['Store_Size_sqft', 'Advertising_Spend', 'Footfall_per_day', 'Items_Sold', 'Discount_percent']]
y = df['Revenue']

# STEP 3: TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train:", len(X_train), "  Test:", len(X_test))

# STEP 4: TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)

# STEP 5: PREDICT
y_pred = model.predict(X_test)

# STEP 6: METRICS
mae    = mean_absolute_error(y_test, y_pred)
mse    = mean_squared_error(y_test, y_pred)
rmse   = np.sqrt(mse)
r2     = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)

print("MAE   :", round(mae, 2))
print("MSE   :", round(mse, 2))
print("RMSE  :", round(rmse, 2))
print("R2    :", round(r2, 4))
print("Adj R2:", round(adj_r2, 4))

# PLOT 1: Simple Scatter Plot
plt.figure(figsize=(8, 5))
plt.scatter(df['Store_Size_sqft'], df['Revenue'], color='blue', label='Actual')
plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Store Size vs Revenue')
plt.legend()
plt.show()

# PLOT 2: Scatter + Regression Line + Predicted Dots
plt.figure(figsize=(8, 5))

# Blue = Actual
plt.scatter(df['Store_Size_sqft'], df['Revenue'], color='blue', label='Actual')

# Red = Predicted
plt.scatter(df['Store_Size_sqft'], model.predict(X), color='red', label='Predicted')

# Green = Regression Line
x_line = np.linspace(df['Store_Size_sqft'].min(), df['Store_Size_sqft'].max(), 100)
x_line_df = pd.DataFrame({
    'Store_Size_sqft'  : x_line,
    'Advertising_Spend': df['Advertising_Spend'].mean(),
    'Footfall_per_day' : df['Footfall_per_day'].mean(),
    'Items_Sold'       : df['Items_Sold'].mean(),
    'Discount_percent' : df['Discount_percent'].mean()
})
y_line = model.predict(x_line_df)
plt.plot(x_line, y_line, color='green', linewidth=2, label='Regression Line')

plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Store Size vs Revenue with Regression Line')
plt.legend()
plt.show()

# PLOT 3: Blue = Actual, Red = Predicted Dots
plt.figure(figsize=(8, 5))
plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual')
plt.scatter(range(len(y_pred)), y_pred, color='red', label='Predicted')
plt.xlabel('Sample Index')
plt.ylabel('Revenue')
plt.title('Actual vs Predicted Dots')
plt.legend()
plt.show()