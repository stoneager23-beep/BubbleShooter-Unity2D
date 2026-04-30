import pandas as pd
import numpy as np

# ── 1. LOAD ───────────────────────────────────────────────────────────────────
df = pd.read_csv('smoking_raw_dataset.csv')

print("Shape before cleaning:", df.shape)
print("\nNull counts:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())


# ── 2. DROP DUPLICATES ────────────────────────────────────────────────────────
df.drop_duplicates(inplace=True)
print("\nShape after dropping duplicates:", df.shape)


# ── 3. STANDARDIZE GENDER ─────────────────────────────────────────────────────
# Map all variations → Male / Female / Other
gender_map = {
    'male': 'Male', 'm': 'Male',
    'female': 'Female', 'f': 'Female',
    'other': 'Other'
}
df['Gender'] = df['Gender'].str.strip().str.lower().map(gender_map)
# Anything that didn't match (including NaN) stays NaN — fill with mode
df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)


# ── 4. STANDARDIZE SMOKING_STATUS (Target Label) ──────────────────────────────
def clean_label(val):
    if pd.isna(val):
        return np.nan
    val = str(val).strip().lower()
    if val in ['smoker', 'yes']:
        return 'Smoker'
    elif val in ['non-smoker', 'non smoker', 'no']:
        return 'Non-Smoker'
    return np.nan

df['Smoking_Status'] = df['Smoking_Status'].apply(clean_label)

# Drop rows where label is still missing (only 2 rows)
df.dropna(subset=['Smoking_Status'], inplace=True)


# ── 5. FIX OUTLIERS & INVALID VALUES ─────────────────────────────────────────
# Age: valid range 0–100
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df.loc[(df['Age'] < 5) | (df['Age'] > 100), 'Age'] = np.nan

# Cigarettes_Per_Day: can't be negative
df['Cigarettes_Per_Day'] = pd.to_numeric(df['Cigarettes_Per_Day'], errors='coerce')
df.loc[df['Cigarettes_Per_Day'] < 0, 'Cigarettes_Per_Day'] = np.nan

# Years_Smoking: valid range 0–80
df['Years_Smoking'] = pd.to_numeric(df['Years_Smoking'], errors='coerce')
df.loc[(df['Years_Smoking'] < 0) | (df['Years_Smoking'] > 80), 'Years_Smoking'] = np.nan

# Income: 0 income is suspicious → treat as missing
df['Income_PKR_Thousands'] = pd.to_numeric(df['Income_PKR_Thousands'], errors='coerce')
df.loc[df['Income_PKR_Thousands'] == 0, 'Income_PKR_Thousands'] = np.nan


# ── 6. FILL MISSING NUMERICAL VALUES WITH MEDIAN ─────────────────────────────
num_cols = ['Age', 'Cigarettes_Per_Day', 'Income_PKR_Thousands', 'Years_Smoking']
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)


# ── 7. FINAL CHECK ────────────────────────────────────────────────────────────
print("\n✅ Shape after cleaning:", df.shape)
print("\nNull counts after cleaning:\n", df.isnull().sum())
print("\nUnique Gender values:", df['Gender'].unique())
print("Unique Smoking_Status values:", df['Smoking_Status'].unique())
print("\nData types:\n", df.dtypes)
print("\nSample:\n", df.head())


# ── 8. SAVE CLEANED DATASET ───────────────────────────────────────────────────
df.to_csv('smoking_cleaned_dataset.csv', index=False)
print("\n✅ Cleaned dataset saved!")