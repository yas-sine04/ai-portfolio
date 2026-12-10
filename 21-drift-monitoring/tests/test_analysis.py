import numpy as np
import pandas as pd

from drift_monitor import analysis, policies


def test_confusion_counts():
    flag = pd.Series([True, True, False, False, True])
    truth = pd.Series([True, False, True, False, False])
    c = analysis.confusion(flag, truth)
    assert (c["vrais_positifs"], c["faux_positifs"], c["manques"]) == (1, 2, 1)
    assert c["precision"] == 1 / 3 and c["rappel"] == 0.5


def test_difference_in_differences_recovers_a_known_effect():
    rng = np.random.default_rng(0)
    rows = []
    for year, cbd_bias in [(2024, -2.0), (2025, -0.5)]:          # +1,5 min dans la zone de péage
        for day in pd.date_range(f"{year}-03-01", f"{year}-12-31"):
            n, n_cbd = 500, 100
            other = -1.0 + 0.2 * (year == 2025)                   # +0,2 min ailleurs : tendance commune
            rows.append({"jour": day.strftime("%Y-%m-%d"), "courses": n, "courses_peage": n_cbd,
                         "somme_err_peage": n_cbd * (cbd_bias + rng.normal(0, 0.1)),
                         "somme_err": n_cbd * cbd_bias + (n - n_cbd) * (other + rng.normal(0, 0.1))})
    out = analysis.did_congestion(pd.DataFrame(rows), n=300)
    assert abs(out["difference_de_differences"] - 1.3) < 0.05
    assert out["ic_bas"] < 1.3 < out["ic_haut"]


def test_block_bootstrap_spearman_detects_monotone_relation():
    x = np.arange(60, dtype=float)
    rho, lo, hi = analysis.block_bootstrap_spearman(x, x + np.random.default_rng(0).normal(0, 3, 60), n=300)
    assert rho > 0.9 and lo > 0.8


def test_monthly_window_uses_two_full_previous_months():
    ts = pd.Timestamp
    assert policies.monthly_window(ts("2024-05-06")) == (ts("2024-03-01"), ts("2024-05-01"))
    assert policies.monthly_window(ts("2025-01-06")) == (ts("2024-11-01"), ts("2025-01-01"))


def test_paired_day_bootstrap_is_exact_on_constant_gap():
    a = pd.DataFrame({"jour": ["d1", "d2", "d3"], "courses": [10, 10, 10], "somme_abs": [30.0, 40.0, 50.0]})
    b = a.assign(somme_abs=a["somme_abs"] - 5)
    out = policies.paired_day_bootstrap(a, b, n=100)
    assert out["delta_mae"] == 0.5 and out["ic_bas"] == 0.5 and out["ic_haut"] == 0.5


def test_unknown_passengers_share_on_cleaned_trips(city):
    from taxi_eta import config as tconfig
    path = tconfig.RAW / "yellow_tripdata_2024-03.parquet"
    raw = pd.read_parquet(path)
    raw.loc[raw.index[::4], "passenger_count"] = np.nan                     # une course sur quatre
    raw.to_parquet(path)
    share = analysis.unknown_passengers(["2024-02", "2024-03"])
    assert share["2024-02"] == 0.0
    assert abs(share["2024-03"] - 0.25) < 0.02
