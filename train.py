import os
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD DATASET
# =========================

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

class_names = iris.target_names

print("\n===== IRIS DATASET LOADED =====")
print("Features:", list(X.columns))
print("Classes:", list(class_names))
print("Shape:", X.shape)

# =========================
# TRAIN-TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain Samples:", len(X_train))
print("Test Samples:", len(X_test))

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL BUILDING
# =========================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

# Cross-validation (better evaluation)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)

print("\n===== CROSS VALIDATION =====")
print("CV Scores:", cv_scores)
print("Mean CV Accuracy:", np.mean(cv_scores))

# Train model
model.fit(X_train_scaled, y_train)

# =========================
# PREDICTIONS
# =========================

y_pred = model.predict(X_test_scaled)

# =========================
# EVALUATION
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(accuracy, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# SAMPLE PREDICTION
# =========================

sample = np.array([[5.9, 3.0, 5.1, 1.8]])
sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)

print("\n===== SAMPLE PREDICTION =====")
print("Input:", sample)
print("Predicted Class:", class_names[prediction[0]])

# =========================
# SAVED MODEL + SCALER
# =========================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/iris_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and Scaler Saved Successfully!")