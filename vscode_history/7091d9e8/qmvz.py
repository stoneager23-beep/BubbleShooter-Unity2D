import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: LOAD DATA
df = pd.read_csv('clothing_store_raw.csv')
print("Shape:", df.shape)
print(df.head())

# STEP 2: FIX STORE SIZE
df['Store_Size_sqft'] = df['Store_Size_sqft'].replace(['??', 'N/A', 'twenty five hundred'], np.nan)
df['Store_Size_sqft'] = df['Store_Size_sqft'].str.replace('sqft', '', regex=False).str.strip()
df['Store_Size_sqft'] = pd.to_numeric(df['Store_Size_sqft'], errors='coerce')

# STEP 3: FIX DISCOUNT
df['Discount_percent'] = df['Discount_percent'].replace(['ten', 'NULL'], np.nan)
df['Discount_percent'] = df['Discount_percent'].str.replace('%', '', regex=False).str.strip()
df['Discount_percent'] = pd.to_numeric(df['Discount_percent'], errors='coerce')

# STEP 4: REMOVE DUPLICATES
df = df.drop_duplicates()
print("Shape after duplicates removed:", df.shape)

# STEP 5: REMOVE OUTLIERS
cols = ['Advertising_Spend', 'Footfall_per_day', 'Items_Sold', 'Discount_percent', 'Revenue']
for col in cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].where((df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR), np.nan)

# Negative revenue remove karo
df['Revenue'] = df['Revenue'].where(df['Revenue'] > 0, np.nan)

# Store Size 0 bhi outlier hai
df['Store_Size_sqft'] = df['Store_Size_sqft'].replace(0, np.nan)

# STEP 6: FILL MISSING VALUES
cols_all = ['Store_Size_sqft', 'Advertising_Spend', 'Footfall_per_day', 'Items_Sold', 'Discount_percent', 'Revenue']
for col in cols_all:
    df[col] = df[col].fillna(df[col].median())

# STEP 7: SAVE
df.to_csv('clothing_store_clean.csv', index=False)
print("Clean file saved!")
print("Shape:", df.shape)
print(df.describe())

# STEP 8: SCATTER PLOT
plt.scatter(df['Store_Size_sqft'], df['Revenue'], color='blue', label='Data Points')
plt.xlabel('Store Size (sqft)')
plt.ylabel('Revenue')
plt.title('Store Size vs Revenue')
plt.legend()
plt.show()