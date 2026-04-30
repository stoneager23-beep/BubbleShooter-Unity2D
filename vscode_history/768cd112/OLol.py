import pandas as pd
import numpy as np

# ─────────────────────────────────────────
# STEP 1 — Load the raw dataset
# ─────────────────────────────────────────
df = pd.read_excel("game_design_raw_dataset.xlsx")

print("=" * 50)
print("BEFORE CLEANING")
print("=" * 50)
print(f"Shape         : {df.shape}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nSample Data:\n{df.head()}")


# ─────────────────────────────────────────
# STEP 2 — Remove Duplicate Rows
# ─────────────────────────────────────────
before = len(df)
df.drop_duplicates(inplace=True)
print(f"\n[Duplicates] Removed {before - len(df)} duplicate rows")


# ─────────────────────────────────────────
# STEP 3 — Fix Inconsistent Casing
#          (Genre, Platform, Success_Label)
# ─────────────────────────────────────────
df['Genre']         = df['Genre'].str.strip().str.title()
df['Platform']      = df['Platform'].str.strip().str.title()
df['Success_Label'] = df['Success_Label'].str.strip().str.title()

print("\n[Casing] Fixed inconsistent casing in Genre, Platform, Success_Label")


# ─────────────────────────────────────────
# STEP 4 — Handle Invalid Values
#          Metacritic_Score must be 0–100
#          Budget_USD must be > 0
# ─────────────────────────────────────────
invalid_meta = df['Metacritic_Score'] < 0
df.loc[invalid_meta, 'Metacritic_Score'] = np.nan
print(f"[Invalid] Replaced {invalid_meta.sum()} invalid Metacritic scores with NaN")

invalid_budget = df['Budget_USD'] == 0
df.loc[invalid_budget, 'Budget_USD'] = np.nan
print(f"[Invalid] Replaced {invalid_budget.sum()} zero Budget values with NaN")


# ─────────────────────────────────────────
# STEP 5 — Handle Outliers using IQR
#          Applied to: Metacritic_Score, Budget_USD
# ─────────────────────────────────────────
def remove_outliers_iqr(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = ((df[col] < lower) | (df[col] > upper))
    df.loc[outliers, col] = np.nan
    print(f"[Outliers] {col}: {outliers.sum()} outliers replaced with NaN  (range: {lower:.2f} – {upper:.2f})")

remove_outliers_iqr(df, 'Metacritic_Score')
remove_outliers_iqr(df, 'Budget_USD')


# ─────────────────────────────────────────
# STEP 6 — Handle Missing Values
#          Numerical  → fill with Median
#          Categorical → fill with Mode
# ─────────────────────────────────────────
# Numerical columns
for col in ['Metacritic_Score', 'Budget_USD']:
    median_val = df[col].median()
    missing = df[col].isnull().sum()
    df[col].fillna(median_val, inplace=True)
    print(f"[Missing] {col}: filled {missing} NaN with median = {median_val:.2f}")

# Categorical columns
for col in ['Genre', 'Platform', 'Success_Label']:
    mode_val = df[col].mode()[0]
    missing = df[col].isnull().sum()
    df[col].fillna(mode_val, inplace=True)
    print(f"[Missing] {col}: filled {missing} NaN with mode = '{mode_val}'")


# ─────────────────────────────────────────
# STEP 7 — Fix Data Types
# ─────────────────────────────────────────
df['Metacritic_Score'] = df['Metacritic_Score'].astype(float).round(1)
df['Budget_USD']       = df['Budget_USD'].astype(int)
df['Genre']            = df['Genre'].astype('category')
df['Platform']         = df['Platform'].astype('category')
df['Success_Label']    = df['Success_Label'].astype('category')

print("\n[Types] Data types fixed")


# ─────────────────────────────────────────
# STEP 8 — Reset Index
# ─────────────────────────────────────────
df.reset_index(drop=True, inplace=True)


# ─────────────────────────────────────────
# STEP 9 — Final Summary
# ─────────────────────────────────────────
print("\n" + "=" * 50)
print("AFTER CLEANING")
print("=" * 50)
print(f"Shape         : {df.shape}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nValue Counts — Success_Label:\n{df['Success_Label'].value_counts()}")
print(f"\nValue Counts — Genre:\n{df['Genre'].value_counts()}")
print(f"\nStatistics:\n{df.describe()}")
print(f"\nSample Cleaned Data:\n{df.head(10)}")


# ─────────────────────────────────────────
# STEP 10 — Save Cleaned Dataset
# ─────────────────────────────────────────
df.to_excel("game_design_cleaned_dataset.xlsx", index=False)
df.to_csv("game_design_cleaned_dataset.csv", index=False)
print("\n[Saved] game_design_cleaned_dataset.xlsx")
print("[Saved] game_design_cleaned_dataset.csv")