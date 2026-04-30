import pandas as pd
import numpy as np

# ============================================
# STEP 1: LOAD DATA
# ============================================
df = pd.read_csv('clothing_store_raw.csv')

print("="*50)
print("STEP 1: ORIGINAL DATA INFO")
print("="*50)
print("Shape:", df.shape)
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nFirst 5 Rows:")
print(df.head())

# ============================================
# STEP 2: FIX WRONG DATA TYPES - Store_Size
# ============================================
print("\n" + "="*50)
print("STEP 2: FIX STORE_SIZE_SQFT COLUMN")
print("="*50)

df['Store_Size_sqft'] = df['Store_Size_sqft'].replace(
    ['??', 'N/A', 'twenty five hundred'], np.nan
)
df['Store_Size_sqft'] = df['Store_Size_sqft'].str.replace('sqft', '', regex=False).str.strip()
df['Store_Size_sqft'] = pd.to_numeric(df['Store_Size_sqft'], errors='coerce')

print("Store_Size_sqft dtype after fix:", df['Store_Size_sqft'].dtype)

# ============================================
# STEP 3: FIX INCONSISTENT FORMAT - Discount
# ============================================
print("\n" + "="*50)
print("STEP 3: FIX DISCOUNT_PERCENT COLUMN")
print("="*50)

df['Discount_percent'] = df['Discount_percent'].replace(
    ['ten', 'NULL'], np.nan
)
df['Discount_percent'] = df['Discount_percent'].str.replace('%', '', regex=False).str.strip()
df['Discount_percent'] = pd.to_numeric(df['Discount_percent'], errors='coerce')

print("Discount_percent dtype after fix:", df['Discount_percent'].dtype)

# ============================================
# STEP 4: REMOVE DUPLICATES
# ============================================
print("\n" + "="*50)
print("STEP 4: REMOVE DUPLICATES")
print("="*50)

print("Duplicates before:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates after:", df.duplicated().sum())
print("Shape after removing duplicates:", df.shape)

# ============================================
# STEP 5: HANDLE OUTLIERS (IQR METHOD)
# ============================================
print("\n" + "="*50)
print("STEP 5: HANDLE OUTLIERS")
print("="*50)

cols_to_check = ['Advertising_Spend', 'Footfall_per_day',
                  'Items_Sold', 'Discount_percent', 'Revenue']

for col in cols_to_check:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)][col].count()
    print(f"{col}: {outliers} outliers found → replaced with NaN")

    df[col] = df[col].where((df[col] >= lower) & (df[col] <= upper), np.nan)

# Store_Size 0 bhi outlier hai
df['Store_Size_sqft'] = df['Store_Size_sqft'].replace(0, np.nan)

print("\nMissing values after outlier removal:")
print(df.isnull().sum())

# ============================================
# STEP 6: FILL MISSING VALUES WITH MEDIAN
# ============================================
print("\n" + "="*50)
print("STEP 6: FILL MISSING VALUES")
print("="*50)

num_cols = ['Store_Size_sqft', 'Advertising_Spend', 'Footfall_per_day',
            'Items_Sold', 'Discount_percent', 'Revenue']

for col in num_cols:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"{col} → filled with median: {median_val:.2f}")

# ============================================
# STEP 7: FINAL CHECK & SAVE
# ============================================
print("\n" + "="*50)
print("STEP 7: FINAL CLEAN DATASET")
print("="*50)
print("Shape:", df.shape)
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistics:")
print(df.describe())

df.to_csv('clothing_store_clean.csv', index=False)
print("\n✅ Clean dataset saved as 'clothing_store_clean.csv'!")