
# =========================
# STEP 1: Import Libraries
# =========================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

# =========================
# STEP 2: Load CLEANED Dataset
# =========================
df = pd.read_csv("game_design_cleaned_dataset.csv")

print("========== DATA LOADED ==========")
print(df.head())


# =========================
# STEP 3: Encode Target Variable
# Success_Label → Numeric
# =========================
# Hit = 1, others = 0
df['Success_Label'] = df['Success_Label'].apply(lambda x: 1 if x == 'Hit' else 0)


# =========================
# STEP 4: Encode Categorical Features
# =========================
df['Genre'] = df['Genre'].astype('category').cat.codes
df['Platform'] = df['Platform'].astype('category').cat.codes


# =========================
# STEP 5: Features & Target
# =========================
X = df[['Genre', 'Platform', 'Metacritic_Score', 'Budget_USD']]
y = df['Success_Label']


# =========================
# STEP 6: Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# =========================
# STEP 7: Logistic Regression (NO Regularization)
# =========================
model = LogisticRegression(penalty=None, max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n========== LOGISTIC REGRESSION ==========")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)


# =========================
# STEP 8: L2 Regularization (Ridge)
# =========================
model_l2 = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
model_l2.fit(X_train, y_train)

y_pred_l2 = model_l2.predict(X_test)

print("\n========== L2 REGULARIZATION ==========")
print("Accuracy :", accuracy_score(y_test, y_pred_l2))
print("Precision:", precision_score(y_test, y_pred_l2))
print("Recall   :", recall_score(y_test, y_pred_l2))


# =========================
# STEP 9: L1 Regularization (Lasso)
# =========================
model_l1 = LogisticRegression(penalty='l1', solver='liblinear', C=1.0, max_iter=1000)
model_l1.fit(X_train, y_train)

y_pred_l1 = model_l1.predict(X_test)

print("\n========== L1 REGULARIZATION ==========")
print("Accuracy :", accuracy_score(y_test, y_pred_l1))
print("Precision:", precision_score(y_test, y_pred_l1))
print("Recall   :", recall_score(y_test, y_pred_l1))


# =========================
# STEP 10: Compare Models
# =========================
print("\n========== MODEL COMPARISON ==========")
print("No Regularization Accuracy :", accuracy_score(y_test, y_pred))
print("L2 Regularization Accuracy :", accuracy_score(y_test, y_pred_l2))
print("L1 Regularization Accuracy :", accuracy_score(y_test, y_pred_l1))

