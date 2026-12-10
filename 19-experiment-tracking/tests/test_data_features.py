import numpy as np
import pandas as pd
import pytest

from taxi_eta import config, data, features


def test_clean_counts_each_exclusion(raw):
    df = pd.read_parquet(raw / "yellow_tripdata_2024-01.parquet")
    clean, counts = data.clean(df, "2024-01")
    assert counts["hors_du_mois"] == 1
    assert counts["zone_inconnue"] == 1
    assert counts["duree_hors_1_120_min"] >= 1
    assert counts["gardees"] == len(clean) == counts["brut"] - sum(
        v for k, v in counts.items() if k not in ("brut", "gardees"))
    assert clean["duration_min"].between(config.MIN_MINUTES, config.MAX_MINUTES).all()


def test_zone_table_from_shapefile(raw):
    z = data.zone_table(str(raw))
    assert list(z.index) == [1, 2, 3, 4, 5, 6]
    assert z.loc[1, "airport"] == 1 and z.loc[2, "airport"] == 0
    # carré de 5000 pieds de côté : centroïde au milieu, taille = côté
    assert z.loc[2, "x_km"] == pytest.approx(12500 * config.FEET_TO_KM)
    assert z.loc[2, "size_km"] == pytest.approx(5000 * config.FEET_TO_KM)


def test_features_geometry_and_time(raw):
    z = data.zone_table(str(raw))
    req = pd.DataFrame({"pickup_datetime": ["2024-01-15 08:30", "2024-01-20 23:10"],
                        "PULocationID": [2, 5], "DOLocationID": [3, 5], "passenger_count": [1, None]})
    X = features.build(req, z)
    assert X.loc[0, "dist_km"] == pytest.approx(10000 * config.FEET_TO_KM)
    assert X.loc[1, "dist_km"] == 0 and X.loc[1, "same_zone"] == 1
    assert X.loc[0, "holiday"] == 1          # Martin Luther King Day
    assert X.loc[1, "weekend"] == 1 and X.loc[1, "minute_of_day"] == 23 * 60 + 10
    assert np.isnan(X.loc[1, "passenger_count"])
    assert features.LEAKY not in X.columns   # la distance mesurée n'est jamais là par défaut


def test_unknown_zone_is_rejected(raw):
    z = data.zone_table(str(raw))
    req = pd.DataFrame({"pickup_datetime": ["2024-01-15 08:30"], "PULocationID": [264], "DOLocationID": [3]})
    with pytest.raises(ValueError, match="zone inconnue"):
        features.build(req, z)


def test_select_groups():
    assert features.select(None, ["zones"]) == features.GROUPS["zones"]
    assert features.select(None, ["zones"], leaky=True)[-1] == features.LEAKY
    assert set(features.ALL_FEATURES) == {c for g in features.GROUPS.values() for c in g}
