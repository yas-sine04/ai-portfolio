import json

import pandas as pd

from drift_monitor import backfill, config


def test_openmetrics_history_is_well_formed(city, tmp_path):
    cols = {"semaine": ["2024-03-04", "2024-03-11"], "phase": ["controle", "controle"], "mae": [3.4, 3.5],
            "biais": [-0.9, -0.8], "biais_peage": [-1.2, -1.0], "part_colonnes_derive": [0.0, 0.0],
            "derive_prediction": [0.03, 0.02]}
    for c in config.NUMERICAL + config.CATEGORICAL:
        cols[f"score_{c}"] = [0.01, 0.02]
    pd.DataFrame(cols).to_csv(config.REPORTS / "hebdo.csv", index=False)
    (config.REPORTS / "reference.json").write_text(json.dumps({"seuil_alerte_performance": 3.817}))
    out = backfill.write(tmp_path / "h.om")
    lines = (tmp_path / "h.om").read_text().splitlines()
    assert lines[-1] == "# EOF"
    samples = [ln for ln in lines if not ln.startswith("#")]
    assert len(samples) == out["echantillons"] == 2 * (6 + 6)
    first = next(ln for ln in samples if ln.startswith("taxi_hebdo_mae_minutes"))
    assert first == 'taxi_hebdo_mae_minutes{phase="controle"} 3.4 1710115200'   # lundi 11 mars 2024 0 h UTC
    names = [ln.split("{")[0].split(" ")[0] for ln in samples]
    assert names == sorted(names, key=names.index)                             # familles contiguës
