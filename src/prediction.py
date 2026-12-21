
import joblib
import pandas as pd
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_churn(customer_data):
    """
    Predict whether a customer is likely to leave.
    customer_data: dictionary containing customer features.
    """

    df = pd.DataFrame([customer_data])

    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]

    churn_probability = probabilities[1]

    return {
        "prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(float(churn_probability) * 100, 2),
        "risk_level": (
            "High" if churn_probability >= 0.7
            else "Medium" if churn_probability >= 0.4
            else "Low"
        )
    }


if __name__ == "__main__":

    customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 140.0
    }

    result = predict_churn(customer)

    print("\nCUSTOMER CHURN PREDICTION")
    print("------------------------")
    print("Prediction:", result["prediction"])
    print("Churn probability:", result["churn_probability"], "%")
    print("Risk level:", result["risk_level"])
