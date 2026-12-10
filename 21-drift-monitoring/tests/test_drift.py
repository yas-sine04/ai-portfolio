import numpy as np
import pandas as pd

from drift_monitor import drift, windows


def test_identical_windows_show_no_drift(city):
    ref = windows.month("2024-03")
    frame = drift.monitoring_frame(ref, np.full(len(ref), 10.0))
    out = drift.measure(frame, frame)
    assert out["part_colonnes_derive"] == 0 and not out["alerte_derive"]
    assert set(out["colonnes"]) == {"heure", "distance_km", "jour_semaine", "zone_depart", "zone_arrivee", "passagers"}


def test_shifted_hours_are_flagged_on_that_column_only(city):
    ref = windows.month("2024-03")
    cur = ref.assign(pickup_datetime=ref["pickup_datetime"] + pd.Timedelta(hours=8))   # même jour pour la plupart
    cur = cur[cur["pickup_datetime"].dt.day_of_week == ref["pickup_datetime"].dt.day_of_week]
    a = drift.monitoring_frame(ref, np.full(len(ref), 10.0))
    b = drift.monitoring_frame(cur, np.full(len(cur), 10.0))
    out = drift.measure(a, b)
    assert out["colonnes"]["heure"]["derive"]
    assert not out["colonnes"]["zone_depart"]["derive"]
    assert out["part_colonnes_derive"] < 0.5 and not out["alerte_derive"]      # une colonne sur six


def test_week_boundaries(city):
    from drift_monitor import config
    weeks = windows.week_starts(config.REPLAY_START, config.REPLAY_END)
    assert len(weeks) == 91 and weeks[0].day_name() == "Monday" and weeks[-1] == pd.Timestamp("2025-12-22")
    w = windows.trips_between(pd.Timestamp("2024-02-26"), pd.Timestamp("2024-03-04"))   # à cheval sur deux mois
    assert w["pickup_datetime"].min() >= pd.Timestamp("2024-02-26")
    assert w["pickup_datetime"].max() < pd.Timestamp("2024-03-04")
    assert set(w["pickup_datetime"].dt.month) == {2, 3}
