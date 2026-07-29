import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ===========================
# Load Dataset
# ===========================
df = pd.read_csv("data/Customer-Churn.csv")

# Remove customerID
if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# ===========================
# Encode Categorical Features
# ===========================
encoders = {}

for col in df.columns:
    if col != "Churn" and not pd.api.types.is_numeric_dtype(df[col]):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

# Encode target if necessary
if not pd.api.types.is_numeric_dtype(df["Churn"]):
    churn_encoder = LabelEncoder()
    df["Churn"] = churn_encoder.fit_transform(df["Churn"])

# ===========================
# Features & Target
# ===========================
X = df.drop("Churn", axis=1)
y = df["Churn"]

# ===========================
# Train Test Split
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ===========================
# Train Model
# ===========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ===========================
# Predictions
# ===========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")

# ===========================
# Save Model
# ===========================
os.makedirs("model", exist_ok=True)
os.makedirs("static", exist_ok=True)

joblib.dump(model, "model/churn_model.pkl")
joblib.dump(encoders, "model/encoders.pkl")

# ===========================
# Feature Importance
# ===========================
importance = model.feature_importances_

plt.figure(figsize=(10, 6))
plt.barh(X.columns, importance)

plt.title("Feature Importance")
plt.xlabel("Importance")

plt.tight_layout()

plt.savefig("static/feature_importance.png")

plt.close()

# ===========================
# Confusion Matrix
# ===========================
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(cmap="Blues", ax=ax)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("static/confusion_matrix.png")

plt.close()

print("Model saved successfully!")
print("Feature Importance saved.")
print("Confusion Matrix saved.")