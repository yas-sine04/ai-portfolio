"""Agrégation des 46 M de lignes M5 au niveau magasin x rayon x jour, avec DuckDB."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .config import PROCESSED, RAW_DIR

AGG_SQL = """
WITH t AS (
    SELECT item_id::VARCHAR AS item_id, timestamp, demand FROM read_parquet('{raw}/target.parquet')
),
p AS (
    SELECT item_id::VARCHAR AS item_id, timestamp, sell_price, snap_CA, snap_TX, snap_WI
    FROM read_parquet('{raw}/temporal.parquet')
),
s AS (
    SELECT item_id::VARCHAR AS item_id, store_id::VARCHAR AS store_id, dept_id::VARCHAR AS dept_id,
           state_id::VARCHAR AS state_id
    FROM read_parquet('{raw}/static.parquet')
),
item_ref AS (   -- prix de référence de chaque article : médiane sur tout l'historique
    SELECT item_id, median(sell_price) AS ref_price FROM p WHERE sell_price IS NOT NULL GROUP BY item_id
)
SELECT
    s.store_id, s.dept_id, s.state_id,
    s.store_id || '__' || s.dept_id AS series_id,
    t.timestamp AS date,
    sum(t.demand)                                   AS units,
    sum(t.demand * p.sell_price)                    AS revenue,
    avg(p.sell_price / r.ref_price)                 AS price_index,   -- < 1 = promotions
    count(p.sell_price)                             AS n_items_on_sale,
    max(CASE s.state_id WHEN 'CA' THEN p.snap_CA WHEN 'TX' THEN p.snap_TX ELSE p.snap_WI END) AS snap
FROM t
JOIN s USING (item_id)
LEFT JOIN p USING (item_id, timestamp)
LEFT JOIN item_ref r USING (item_id)
GROUP BY ALL
ORDER BY series_id, date
"""


def parse_holidays(path: Path) -> pd.DataFrame:
    """Le fichier est au format 'Nom=date1,date2/Nom2=...'."""
    rows = []
    for chunk in path.read_text().strip().split("/"):
        name, dates = chunk.split("=")
        rows += [(pd.Timestamp(d), name) for d in dates.split(",")]
    return pd.DataFrame(rows, columns=["date", "event"]).sort_values("date").reset_index(drop=True)


def build_dataset(raw_dir: Path = RAW_DIR, out: Path = PROCESSED, force: bool = False) -> pd.DataFrame:
    if out.exists() and not force:
        return pd.read_parquet(out)
    if not (raw_dir / "target.parquet").exists():
        raise FileNotFoundError(f"{raw_dir} vide. Lancez scripts/download_data.sh")
    con = duckdb.connect()
    con.execute("SET threads TO 4; SET memory_limit = '8GB'; SET enable_progress_bar = false")
    df = con.execute(AGG_SQL.format(raw=raw_dir.as_posix())).df()
    df["date"] = pd.to_datetime(df["date"])
    df["snap"] = df["snap"].fillna(0).astype("int8")
    validate(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def validate(df: pd.DataFrame) -> None:
    """Contrôles de qualité : séries complètes, pas de doublons, pas de ventes négatives."""
    if df.duplicated(["series_id", "date"]).any():
        raise ValueError("Doublons (series_id, date)")
    if (df["units"] < 0).any():
        raise ValueError("Ventes négatives")
    lengths = df.groupby("series_id")["date"].agg(["min", "max", "count"])
    expected = (lengths["max"] - lengths["min"]).dt.days + 1
    if (lengths["count"] != expected).any():
        raise ValueError("Séries avec des jours manquants")
