import numpy as np
import pandas as pd
import pytest

from forecast import metrics as M
from forecast.backtest import fold_origins
from forecast.data import parse_holidays, validate
from forecast.features import build_features, feature_names
from forecast.models import GlobalLGBM, ets, moving_average_dow, seasonal_naive


def make_panel(n_days: int = 500, series=("CA_1__FOODS_1", "TX_1__HOBBIES_1")) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2014-01-01", periods=n_days, freq="D")
    rows = []
    for sid in series:
        store, dept = sid.split("__")
        weekly = 100 + 30 * np.sin(2 * np.pi * np.arange(n_days) / 7)
        units = rng.poisson(weekly)
        rows.append(pd.DataFrame({"store_id": store, "dept_id": dept, "state_id": store[:2], "series_id": sid,
                                  "date": dates, "units": units.astype(float), "revenue": units * 2.0,
                                  "price_index": 1.0, "n_items_on_sale": 50, "snap": 0}))
    return pd.concat(rows, ignore_index=True)


HOLIDAYS = pd.DataFrame({"date": pd.to_datetime(["2014-12-25"]), "event": ["Christmas"]})


def test_metrics():
    y, f = np.array([10, 20, 30.0]), np.array([12, 18, 30.0])
    assert M.wape(y, f) == pytest.approx(4 / 60)
    assert M.bias(y, f) == pytest.approx(0.0)
    assert M.rmsse(y, y, history=np.arange(10.0)) == 0.0
    assert M.coverage(y, y - 1, y + 1) == 1.0


def test_baselines_shapes_and_values():
    h = pd.Series(np.tile(np.arange(7.0), 10))
    assert np.array_equal(seasonal_naive(h, 14), np.tile(np.arange(7.0), 2))
    assert np.allclose(moving_average_dow(h, 7), np.arange(7.0))
    f = ets(pd.Series(make_panel(400).query("series_id=='CA_1__FOODS_1'")["units"].values), 28)
    assert f.shape == (28,) and (f >= 0).all()


def test_features_have_no_future_leakage():
    panel = make_panel()
    feat = build_features(panel, HOLIDAYS)
    one = feat[feat.series_id == "CA_1__FOODS_1"].reset_index(drop=True)
    assert one.loc[100, "lag_28"] == pytest.approx(np.log1p(one.loc[72, "units"]))
    # Modifier les ventes après la date t ne doit changer aucune feature jusqu'à t + 28
    t = 300
    altered = panel.copy()
    m = (altered.series_id == "CA_1__FOODS_1") & (altered.date > panel.date.unique()[t])
    altered.loc[m, "units"] *= 10
    feat2 = build_features(altered, HOLIDAYS)
    two = feat2[feat2.series_id == "CA_1__FOODS_1"].reset_index(drop=True)
    cols = [c for c in feature_names(feat) if c.startswith(("lag", "roll", "same", "trend"))]
    pd.testing.assert_frame_equal(one.loc[: t + 28, cols], two.loc[: t + 28, cols])
    assert (one.loc[one.date == "2014-12-25", "event"] == "Christmas").all()
    assert one.loc[one.date == "2014-12-24", "event_tomorrow"].item() == 1


def test_global_lgbm_intervals_are_ordered():
    feat = build_features(make_panel(), HOLIDAYS).dropna(subset=["lag_364"])
    feats = feature_names(feat)
    model = GlobalLGBM(n_rounds=50).fit(feat[feats], feat["y"])
    p = model.predict(feat[feats].head(50))
    assert ((p["lo"] <= p["pred"]) & (p["pred"] <= p["hi"])).all()
    assert (p >= 0).all().all()


def test_validate_detects_gaps_and_duplicates():
    panel = make_panel(60)
    validate(panel)
    with pytest.raises(ValueError):
        validate(panel.drop(index=10))
    with pytest.raises(ValueError):
        validate(pd.concat([panel, panel.head(1)]))


def test_parse_holidays(tmp_path):
    p = tmp_path / "h.txt"
    p.write_text("Christmas=2015-12-25,2014-12-25/Easter=2015-04-05")
    h = parse_holidays(p)
    assert len(h) == 3 and h["date"].is_monotonic_increasing


def test_fold_origins_are_contiguous():
    dates = pd.Series(pd.date_range("2020-01-01", "2020-12-31"))
    o = fold_origins(dates, 3, 28)
    assert [(b - a).days for a, b in zip(o, o[1:])] == [28, 28]
    assert o[-1] + pd.Timedelta(days=28) == dates.max()
