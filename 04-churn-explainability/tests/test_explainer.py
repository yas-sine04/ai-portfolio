import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from churn.data import add_features, clean, split_xy
from churn.features import build_preprocessor
from churn_explain.explainer import CONCEPTS, ChurnExplainer, feature_groups, format_value, to_concepts


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    n = 400
    raw = pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n), "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(["Yes", "No"], n), "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": rng.integers(0, 72, n), "PhoneService": "Yes",
        "MultipleLines": rng.choice(["Yes", "No"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        **{c: rng.choice(["Yes", "No"], n) for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                                     "TechSupport", "StreamingTV", "StreamingMovies"]},
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Credit card (automatic)"], n),
        "MonthlyCharges": rng.uniform(20, 110, n).round(2),
    })
    raw["TotalCharges"] = (raw["tenure"] * raw["MonthlyCharges"]).astype(str)
    risk = (raw["Contract"] == "Month-to-month") * 1.5 - raw["tenure"] / 30
    raw["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-risk)), "Yes", "No")
    X, y = split_xy(add_features(clean(raw)))
    pipe = Pipeline([("prep", build_preprocessor(X, scale=False)),
                     ("model", LGBMClassifier(n_estimators=50, verbose=-1))]).fit(X, y)
    return pipe, X


def test_groups_partition_all_columns(fitted):
    pipe, X = fitted
    groups = feature_groups(pipe)
    idx = sorted(i for v in groups.values() for i in v)
    assert idx == list(range(len(pipe.named_steps["prep"].get_feature_names_out())))
    assert set(groups) == set(X.columns)


def test_shap_additivity(fitted):
    pipe, X = fitted
    ex = ChurnExplainer(pipe, X)
    sv, base = ex.shap_values(X.head(30))
    p = pipe.predict_proba(X.head(30))[:, 1]
    assert np.allclose(base + sv.sum(axis=1), np.log(p / (1 - p)), atol=1e-5)
    concepts = to_concepts(sv)
    assert np.allclose(concepts.sum(axis=1), sv.sum(axis=1))  # aucune variable perdue ni comptée 2 fois


def test_concepts_cover_every_feature(fitted):
    _, X = fitted
    covered = [f for fs in CONCEPTS.values() for f in fs]
    assert sorted(covered) == sorted(set(covered))  # pas de doublon
    assert set(X.columns) <= set(covered)


def test_reasons_are_distinct_concepts(fitted):
    pipe, X = fitted
    r = ChurnExplainer(pipe, X).reasons(X.iloc[[0]], top_k=3)
    assert len(r) == 3 and len({x["concept"] for x in r}) == 3
    assert all(x["direction"] in {"augmente", "diminue"} and x["text"] for x in r)


def test_format_value():
    assert format_value("tenure", 5) == "5 mois"
    assert format_value("is_month_to_month", 1) == "oui"
    assert format_value("monthly_charges", 70.4) == "70 $"
    assert format_value("contract", "Two year") == "2 ans"
