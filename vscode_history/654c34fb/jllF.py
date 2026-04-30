# =========================
# Step 1: Import Libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# =========================
# Step 2: Load Raw Dataset
# =========================
df = pd.read_csv("smoking_raw_dataset.csv")
print("========== BEFORE CLEANING ==========")
print(df.info())
print(df.head())

# =========================
# Step 3: Data Cleaning
# =========================

# --- 3a. Remove Duplicates ---
print("\n--- Duplicates before:", df.duplicated().sum())
df = df.drop_duplicates()
print("--- Duplicates after:", df.duplicated().sum())
print(df.head())

# --- 3b. Standardize Gender ---
print("\n--- Gender unique values before:", df['Gender'].unique())
gender_map = {'male':'Male','m':'Male','female':'Female','f':'Female','other':'Other'}
df['Gender'] = df['Gender'].str.strip().str.lower().map(gender_map)
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
print("--- Gender unique values after:", df['Gender'].unique())
print(df[['Gender']].head())

# --- 3c. Standardize Smoking_Status (target label) ---
print("\n--- Smoking_Status unique values before:", df['Smoking_Status'].unique())
def clean_label(val):
    if pd.isna(val): return np.nan
    v = str(val).strip().lower()
    if v in ['smoker', 'yes']: return 1
    if v in ['non-smoker', 'non smoker', 'no']: return 0
    return np.nan

df['Smoking_Status'] = df['Smoking_Status'].apply(clean_label)
df = df.dropna(subset=['Smoking_Status'])
print("--- Smoking_Status unique values after:", df['Smoking_Status'].unique())
print(df[['Smoking_Status']].head())

# --- 3d. Fix Outliers ---
print("\n--- Null counts before fixing outliers:\n", df.isnull().sum())

df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df.loc[(df['Age'] < 5) | (df['Age'] > 100), 'Age'] = np.nan

df['Cigarettes_Per_Day'] = pd.to_numeric(df['Cigarettes_Per_Day'], errors='coerce')
df.loc[df['Cigarettes_Per_Day'] < 0, 'Cigarettes_Per_Day'] = np.nan

df['Years_Smoking'] = pd.to_numeric(df['Years_Smoking'], errors='coerce')
df.loc[(df['Years_Smoking'] < 0) | (df['Years_Smoking'] > 80), 'Years_Smoking'] = np.nan

df['Income_PKR_Thousands'] = pd.to_numeric(df['Income_PKR_Thousands'], errors='coerce')
df.loc[df['Income_PKR_Thousands'] == 0, 'Income_PKR_Thousands'] = np.nan

print("--- Null counts after fixing outliers:\n", df.isnull().sum())
print(df.head())

# --- 3e. Fill missing numeric values with column mean ---
print("\n--- Null counts before fillna:\n", df.isnull().sum())
df = df.fillna(df.mean(numeric_only=True))
print("--- Null counts after fillna:\n", df.isnull().sum())
print(df.head())

print("\n========== AFTER CLEANING ==========")
print(df.info())

# Save cleaned dataset
df.to_csv("smoking_cleaned_dataset.csv", index=False)

# =========================
# Step 4: Scatter Plot (Clean Data)
# =========================
plt.figure(figsize=(8, 5))
plt.scatter(df['Cigarettes_Per_Day'], df['Smoking_Status'], alpha=0.5)
plt.xlabel("Cigarettes Per Day")
plt.ylabel("Smoking Status (0 = Non-Smoker, 1 = Smoker)")
plt.title("Scatter Plot of Cleaned Data")
plt.show()

# =========================
# Step 5: Prepare Features & Target
# =========================
# Encode Gender to numeric for model (Male=0, Female=1, Other=2)
gender_enc = df['Gender'].map({'Male': 0, 'Female': 1, 'Other': 2}).fillna(0)

X = np.column_stack([
    df['Age'].values,
    df['Cigarettes_Per_Day'].values,
    df['Income_PKR_Thousands'].values,
    df['Years_Smoking'].values,
    gender_enc.values
])
y = df['Smoking_Status'].values.astype(int)   # 0 = Non-Smoker, 1 = Smoker

# =========================
# Step 6: Fit the Model
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X, y)
print("\n========== MODEL TRAINED ==========")
print("Coefficients:", model.coef_)
print("Intercept   :", model.intercept_)

# =========================
# Step 7: predict_proba() - Calculate Probabilities
# =========================
p = model.predict_proba(X)
print("\n========== PROBABILITIES (first 5) ==========")
print(pd.DataFrame(p, columns=['P(Non-Smoker)', 'P(Smoker)']).head())

# =========================
# Step 8: predict() - Generate Predicted Labels
# =========================
y_pred = model.predict(X)
print("\n========== PREDICTED LABELS (first 10) ==========")
print(y_pred[:10])

# =========================
# Step 9: Compare Predictions with Actual Values
# =========================
comparison = pd.DataFrame({'Actual': y, 'Predicted': y_pred})
comparison['Match'] = comparison['Actual'] == comparison['Predicted']
print("\n========== ACTUAL vs PREDICTED (first 10) ==========")
print(comparison.head(10))
print("Total correct:", comparison['Match'].sum(), "/", len(comparison))

# =========================
# Step 10: Confusion Matrix & Metrics (threshold = 0.5)
# =========================
cm = confusion_matrix(y, y_pred)
TP = cm[1, 1]
FN = cm[1, 0]
FP = cm[0, 1]
TN = cm[0, 0]

accuracy  = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred)
recall    = recall_score(y, y_pred)

print("\n========== CONFUSION MATRIX (threshold = 0.5) ==========")
print(pd.DataFrame(cm,
      index=['Actual Non-Smoker', 'Actual Smoker'],
      columns=['Pred Non-Smoker', 'Pred Smoker']))

print("\nTP =", TP, " | Smoker correctly predicted as Smoker")
print("TN =", TN, " | Non-Smoker correctly predicted as Non-Smoker")
print("FP =", FP, " | Non-Smoker wrongly predicted as Smoker")
print("FN =", FN, " | Smoker wrongly predicted as Non-Smoker")

print("\nAccuracy :", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall   :", round(recall, 3))

# =========================
# Step 11: Readjust Threshold to 0.7
# =========================
y_pred_07 = np.where(p[:, 1] >= 0.7, 1, 0)
cm_07 = confusion_matrix(y, y_pred_07)

TP7 = cm_07[1,1]; FN7 = cm_07[1,0]
FP7 = cm_07[0,1]; TN7 = cm_07[0,0]

accuracy7  = accuracy_score(y, y_pred_07)
precision7 = precision_score(y, y_pred_07, zero_division=0)
recall7    = recall_score(y, y_pred_07, zero_division=0)

print("\n========== CONFUSION MATRIX (threshold = 0.7) ==========")
print(pd.DataFrame(cm_07,
      index=['Actual Non-Smoker', 'Actual Smoker'],
      columns=['Pred Non-Smoker', 'Pred Smoker']))

print("\nAccuracy :", round(accuracy7, 3))
print("Precision:", round(precision7, 3))
print("Recall   :", round(recall7, 3))

# =========================
# Step 12: Scatter Plot (Prediction Result)
# =========================
plt.figure(figsize=(8, 5))
plt.scatter(df['Cigarettes_Per_Day'], df['Smoking_Status'], c=y_pred, cmap='coolwarm', alpha=0.6)
plt.xlabel("Cigarettes Per Day")
plt.ylabel("Smoking Status")
plt.title("Scatter Plot After Classification (Predicted Classes)")
plt.show()

# =========================
# Step 13: Sigmoid Curve Plot
# =========================
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

cpd_range = np.linspace(df['Cigarettes_Per_Day'].min(), df['Cigarettes_Per_Day'].max(), 300)
X_line = np.column_stack([
    [df['Age'].mean()] * 300,
    cpd_range,
    [df['Income_PKR_Thousands'].mean()] * 300,
    [df['Years_Smoking'].mean()] * 300,
    [0] * 300
])
z_line = X_line @ model.coef_.T + model.intercept_
p_line = sigmoid(z_line).flatten()

plt.figure(figsize=(8, 5))
plt.scatter(df['Cigarettes_Per_Day'], y, alpha=0.4, label='Actual Data')
plt.plot(cpd_range, p_line, color='red', linewidth=2, label='Sigmoid Curve')
plt.axhline(0.5, color='gray', linestyle='--', label='Threshold 0.5')
plt.axhline(0.7, color='orange', linestyle='--', label='Threshold 0.7')
plt.xlabel("Cigarettes Per Day")
plt.ylabel("P(Smoker)")
plt.title("Sigmoid Function Fitted on Data")
plt.legend()
plt.show()

# =========================
# Step 14: Confusion Matrix Heatmap
# =========================
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix Heatmap (threshold = 0.5)")
plt.colorbar()
plt.xticks([0, 1], ["Pred Non-Smoker", "Pred Smoker"])
plt.yticks([0, 1], ["Actual Non-Smoker", "Actual Smoker"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
plt.tight_layout()
plt.show()