
# =========================
# STEP 1: Import Libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
# =========================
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
# STEP 8: L2 Regularization
# =========================
model_l2 = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
model_l2.fit(X_train, y_train)

y_pred_l2 = model_l2.predict(X_test)

print("\n========== L2 REGULARIZATION ==========")
print("Accuracy :", accuracy_score(y_test, y_pred_l2))
print("Precision:", precision_score(y_test, y_pred_l2))
print("Recall   :", recall_score(y_test, y_pred_l2))


# =========================
# STEP 9: L1 Regularization
# =========================
model_l1 = LogisticRegression(penalty='l1', solver='liblinear', C=1.0, max_iter=1000)
model_l1.fit(X_train, y_train)

y_pred_l1 = model_l1.predict(X_test)

print("\n========== L1 REGULARIZATION ==========")
print("Accuracy :", accuracy_score(y_test, y_pred_l1))
print("Precision:", precision_score(y_test, y_pred_l1))
print("Recall   :", recall_score(y_test, y_pred_l1))


# =========================
# STEP 10: Model Comparison
# =========================
acc1 = accuracy_score(y_test, y_pred)
acc2 = accuracy_score(y_test, y_pred_l2)
acc3 = accuracy_score(y_test, y_pred_l1)

print("\n========== MODEL COMPARISON ==========")
print("No Reg Accuracy :", acc1)
print("L2 Accuracy     :", acc2)
print("L1 Accuracy     :", acc3)


# =========================
# STEP 11: Scatter Plot (Actual vs Predicted)
# =========================
plt.figure(figsize=(8,5))
plt.scatter(X_test['Metacritic_Score'], y_test, label='Actual', alpha=0.5)
plt.scatter(X_test['Metacritic_Score'], y_pred, label='Predicted', alpha=0.5)
plt.xlabel("Metacritic Score")
plt.ylabel("Success_Label")
plt.title("Actual vs Predicted")
plt.legend()
plt.show()


# =========================
# STEP 12: Confusion Matrix Heatmap
# =========================
plt.figure(figsize=(5,4))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0,1], ["Pred 0","Pred 1"])
plt.yticks([0,1], ["Actual 0","Actual 1"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.show()


# =========================
# STEP 13: Accuracy Comparison Graph
# =========================
models = ['No Reg', 'L2', 'L1']
accuracies = [acc1, acc2, acc3]

plt.figure()
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()


# =========================
# STEP 14: Sigmoid Curve
# =========================
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x_range = np.linspace(X['Metacritic_Score'].min(), X['Metacritic_Score'].max(), 100)

X_line = np.column_stack([
    [df['Genre'].mean()] * 100,
    [df['Platform'].mean()] * 100,
    x_range,
    [df['Budget_USD'].mean()] * 100
])

z = X_line @ model.coef_.T + model.intercept_
p = sigmoid(z).flatten()

plt.figure(figsize=(8,5))
plt.scatter(X['Metacritic_Score'], y, alpha=0.3, label='Actual')
plt.plot(x_range, p, linewidth=2, label='Sigmoid Curve')
plt.axhline(0.5, linestyle='--', label='Threshold')

plt.xlabel("Metacritic Score")
plt.ylabel("Probability")
plt.title("Sigmoid Curve")
plt.legend()
plt.show()

