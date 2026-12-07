from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def write_fixture(raw: Path, n_days: int = 420, seed: int = 0) -> None:
    """Mini jeu M5 synthétique (2 magasins, 2 États, 6 produits) au même format que la source."""
    rng = np.random.default_rng(seed)
    raw.mkdir(parents=True, exist_ok=True)
    skus = ["FOODS_1_001", "FOODS_3_002", "HOBBIES_1_003", "HOUSEHOLD_1_004", "FOODS_2_005", "HOBBIES_2_006"]
    stores = [("CA_1", "CA"), ("TX_1", "TX")]
    items = pd.DataFrame([{"item_id": f"{s}_{st}", "sku_id": s, "dept_id": s.rsplit("_", 1)[0],
                           "cat_id": s.split("_")[0], "store_id": st, "state_id": state}
                          for s in skus for st, state in stores])
    dates = pd.date_range("2014-01-01", periods=n_days, freq="D")
    sales, prices = [], []
    for it in items["item_id"]:
        base = rng.uniform(1, 9)
        price = np.full(n_days, round(rng.uniform(1, 20), 2))
        promo = rng.random(n_days) < 0.1
        price[promo] = (price[promo] * 0.8).round(2)
        units = rng.poisson(base * np.where(promo, 1.3, 1.0))
        sales.append(pd.DataFrame({"item_id": it, "timestamp": dates, "demand": units.astype("float32")}))
        snap = (dates.day <= 10).astype("uint8")
        prices.append(pd.DataFrame({"item_id": it, "timestamp": dates, "snap_CA": snap, "snap_TX": snap,
                                    "snap_WI": snap, "sell_price": price.astype("float32")}))
    items.to_parquet(raw / "static.parquet", index=False)
    pd.concat(sales).to_parquet(raw / "target.parquet", index=False)
    pd.concat(prices).to_parquet(raw / "temporal.parquet", index=False)
    (raw / "calendar-holidays.txt").write_text("Christmas=2014-12-25/NewYear=2014-01-01,2015-01-01")


@pytest.fixture
def raw_dir(tmp_path) -> Path:
    write_fixture(tmp_path / "raw")
    return tmp_path / "raw"
