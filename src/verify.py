
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Check required files
required_files = [
    "dataset/data.csv",
    "models/best_model.pkl",
    "reports/model_comparison.csv",
    "reports/evaluation_metrics.csv",
    "reports/confusion_matrix.png",
    "reports/roc_curve.png",
]

print("\n========== FILE CHECK ==========")

all_files_exist = True

for file in required_files:
    exists = (BASE_DIR / file).is_file()
    print(f"{'OK' if exists else 'MISSING'} - {file}")
    all_files_exist = all_files_exist and exists

# Load dataset and model
df = pd.read_csv(BASE_DIR / "dataset/data.csv")
model = joblib.load(BASE_DIR / "models/best_model.pkl")

print("\n========== DATA CHECK ==========")
print("Dataset shape:", df.shape)
print("Rows:", len(df))
print("Columns:", len(df.columns))

# Prepare test data exactly as during training
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

y = df["Churn"].map({"No": 0, "Yes": 1})
X = df.drop(columns=["customerID", "Churn"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Test prediction
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Recalculate metrics
calculated = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions),
    "Recall": recall_score(y_test, predictions),
    "F1-score": f1_score(y_test, predictions),
    "ROC-AUC": roc_auc_score(y_test, probabilities)
}

saved = pd.read_csv(
    BASE_DIR / "reports/evaluation_metrics.csv"
).iloc[0]

print("\n========== METRICS VERIFICATION ==========")

metrics_match = True

for name, value in calculated.items():
    saved_value = float(saved[name])
    match = abs(value - saved_value) < 0.0001

    print(
        f"{name}: calculated={value:.4f} | "
        f"saved={saved_value:.4f} | "
        f"{'OK' if match else 'MISMATCH'}"
    )

    metrics_match = metrics_match and match

# Final result
print("\n========== FINAL RESULT ==========")

if all_files_exist and metrics_match:
    print("SUCCESS: All checks passed!")
else:
    print("WARNING: Some checks failed. Review the output.")
