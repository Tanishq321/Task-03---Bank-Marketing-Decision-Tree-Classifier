"""
Task 03 - Bank Marketing: Decision Tree Classifier
Author: Intern <Your Name>
Description:
    Build a Decision Tree Classifier on the UCI Bank Marketing dataset.
    Steps:
      - Load dataset (already extracted locally)
      - Preprocess (OneHotEncode categorical, scale numerical)
      - Train/test split
      - Hyperparameter tuning
      - Evaluate performance (metrics, plots)
      - Save model + artifacts
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay
)
import joblib
import scipy.stats as stats

# ------------------------------
# Load Dataset
# ------------------------------
if os.path.exists("bank-additional/bank-additional-full.csv"):
    csv_path = "bank-additional/bank-additional-full.csv"
elif os.path.exists("bank/bank-full.csv"):
    csv_path = "bank/bank-full.csv"
else:
    raise FileNotFoundError("Dataset not found. Place bank-additional-full.csv or bank-full.csv in project folder.")

print("Loading dataset from:", csv_path)
df = pd.read_csv(csv_path, sep=";")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# Target variable: y (yes/no) -> binary
df["y"] = df["y"].map({"yes": 1, "no": 0})

# ------------------------------
# Feature selection
# ------------------------------
X = df.drop(columns=["y"])
y = df["y"].values

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# ------------------------------
# Preprocessing pipeline
# ------------------------------
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", ohe, categorical_cols)
])

# ------------------------------
# Train/Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

# ------------------------------
# Model Pipeline
# ------------------------------
clf = Pipeline([
    ("pre", preprocessor),
    ("dt", DecisionTreeClassifier(random_state=42))
])

# ------------------------------
# Hyperparameter Tuning (RandomizedSearch)
# ------------------------------
param_dist = {
    "dt__criterion": ["gini", "entropy"],
    "dt__max_depth": [4, 6, 8, 10, None],
    "dt__min_samples_split": stats.randint(2, 20),
    "dt__min_samples_leaf": stats.randint(1, 10),
    "dt__class_weight": [None, "balanced"]
}

search = RandomizedSearchCV(
    clf, param_dist, n_iter=10, cv=3, scoring="f1",
    n_jobs=-1, random_state=42, verbose=1
)

print("Starting RandomizedSearchCV...")
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print("Best CV F1:", search.best_score_)

best_model = search.best_estimator_

# ------------------------------
# Evaluate on Test Set
# ------------------------------
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("\nTest set performance:")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"ROC AUC:   {roc_auc:.4f}")

# ------------------------------
# Confusion Matrix
# ------------------------------
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No", "Yes"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Confusion Matrix (Test Set)")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# ------------------------------
# ROC Curve
# ------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
plt.title("ROC Curve (Test Set)")
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.close()

# ------------------------------
# Feature Importances
# ------------------------------
ohe = best_model.named_steps["pre"].named_transformers_["cat"]
if hasattr(ohe, "get_feature_names_out"):
    cat_feature_names = list(ohe.get_feature_names_out(categorical_cols))
else:
    cat_feature_names = []
    for col, cats in zip(categorical_cols, ohe.categories_):
        cat_feature_names.extend([f"{col}_{c}" for c in cats])

feature_names = numeric_cols + cat_feature_names
dt = best_model.named_steps["dt"]
feat_imp = pd.DataFrame({
    "feature": feature_names,
    "importance": dt.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 10 important features:")
print(feat_imp.head(10))

plt.figure(figsize=(10, 6))
sns.barplot(data=feat_imp.head(15), x="importance", y="feature", palette="viridis")
plt.title("Top 15 Feature Importances (Decision Tree)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("feature_importances.png")
plt.close()

# ------------------------------
# Save Model
# ------------------------------
joblib.dump(best_model, "decision_tree_bank_marketing.joblib")
print("\nModel saved as 'decision_tree_bank_marketing.joblib'")
print("Artifacts saved: confusion_matrix.png, roc_curve.png, feature_importances.png")
