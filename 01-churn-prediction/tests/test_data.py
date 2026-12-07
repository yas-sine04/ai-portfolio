import numpy as np
import pytest

from churn.data import add_features, clean, to_snake


def test_to_snake():
    assert to_snake("customerID") == "customer_id"
    assert to_snake("StreamingTV") == "streaming_tv"
    assert to_snake("MonthlyCharges") == "monthly_charges"


def test_clean_handles_blank_total_charges(raw_sample):
    df = clean(raw_sample)
    assert df["total_charges"].isna().sum() == 0
    assert df.loc[df["tenure"] == 0, "total_charges"].iloc[0] == 0.0
    assert set(df["churn"].unique()) <= {0, 1}
    assert df["senior_citizen"].isin(["Yes", "No"]).all()


def test_clean_rejects_duplicate_ids(raw_sample):
    raw_sample.loc[1, "customerID"] = "C0"
    with pytest.raises(ValueError):
        clean(raw_sample)


def test_add_features(raw_sample):
    df = add_features(clean(raw_sample))
    assert (df["n_services"] == 2).all()  # OnlineBackup + StreamingTV
    assert df.loc[df["tenure"] == 0, "avg_monthly_spend"].iloc[0] == 70.0
    assert np.isclose(df.loc[df["tenure"] == 24, "avg_monthly_spend"].iloc[0], 1680.5 / 24)
    assert df["is_month_to_month"].tolist() == [1, 1, 1, 0, 1]
    assert df["auto_payment"].tolist() == [0, 0, 0, 1, 0]
    assert df["tenure_bucket"].tolist() == ["0-6m", "0-6m", "1-2y", "4y+", "0-6m"]
