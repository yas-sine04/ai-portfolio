import pandas as pd
import pytest


@pytest.fixture
def raw_sample() -> pd.DataFrame:
    """Échantillon minimal au format brut du CSV Telco (y compris le cas TotalCharges vide)."""
    base = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 70.0,
    }
    rows = []
    for i, (tenure, total, churn) in enumerate([(0, " ", "No"), (1, "70.0", "Yes"), (24, "1680.5", "No"),
                                                (60, "4200", "No"), (3, "210", "Yes")]):
        rows.append({"customerID": f"C{i}", **base, "tenure": tenure, "TotalCharges": total, "Churn": churn})
    rows[3]["Contract"] = "Two year"
    rows[3]["PaymentMethod"] = "Credit card (automatic)"
    return pd.DataFrame(rows)
