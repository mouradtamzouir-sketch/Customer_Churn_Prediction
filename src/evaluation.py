
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "data.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Prepare data
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

y = df["Churn"].map({"No": 0, "Yes": 1})
X = df.drop(columns=["customerID", "Churn"])

# Same split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load(MODEL_PATH)

# Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Calculate metrics
metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1-score": f1_score(y_test, y_pred),
    "ROC-AUC": roc_auc_score(y_test, y_proba)
}

print("\n========== MODEL EVALUATION ==========")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Churn", "Churn"]
))

# Save metrics
pd.DataFrame([metrics]).to_csv(
    REPORT_DIR / "evaluation_metrics.csv",
    index=False
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

disp.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.savefig(REPORT_DIR / "confusion_matrix.png")
plt.close()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, y_proba)
plt.title("Logistic Regression - ROC Curve")
plt.tight_layout()
plt.savefig(REPORT_DIR / "roc_curve.png")
plt.close()

print("\nEvaluation files saved successfully:")
print(REPORT_DIR / "evaluation_metrics.csv")
print(REPORT_DIR / "confusion_matrix.png")
print(REPORT_DIR / "roc_curve.png")
