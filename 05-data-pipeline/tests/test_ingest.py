import duckdb
import pandas as pd
import pytest

from pipeline.contracts import CONTRACTS, ContractViolation, check_contract
from pipeline.ingest import file_fingerprint, ingest, parse_holidays

SALES = next(c for c in CONTRACTS if c.name == "sales")


def test_parse_holidays():
    rows = parse_holidays("A=2015-01-01,2016-01-01/B=2015-02-02")
    assert rows == [("2015-01-01", "A"), ("2016-01-01", "A"), ("2015-02-02", "B")]


def test_contract_accepts_valid_file(raw_dir):
    stats = check_contract(duckdb.connect(), (raw_dir / "target.parquet").as_posix(), SALES)
    assert stats["rows"] == 12 * 420 and stats["duplicates"] == 0


@pytest.mark.parametrize("corruption, message", [
    (lambda d: d.drop(columns="demand"), "colonne manquante"),
    (lambda d: d.assign(demand=d["demand"].where(d.index % 10 != 0)), "nulles"),
    (lambda d: pd.concat([d, d.head(3)]), "doublons"),
    (lambda d: d.assign(demand=d["demand"].astype(str)), "type"),
])
def test_contract_rejects_corrupted_files(raw_dir, tmp_path, corruption, message):
    bad = tmp_path / "bad.parquet"
    corruption(pd.read_parquet(raw_dir / "target.parquet")).to_parquet(bad)
    with pytest.raises(ContractViolation, match=message):
        check_contract(duckdb.connect(), bad.as_posix(), SALES)


def test_ingest_is_idempotent(raw_dir, tmp_path):
    db = tmp_path / "dw.duckdb"
    first = ingest(raw_dir, db)
    assert first["sales"]["status"] == "loaded"
    second = ingest(raw_dir, db)
    assert second["sales"]["status"] == "skipped"
    con = duckdb.connect(str(db))
    assert con.execute("select count(*) from raw._ingestion_log").fetchone()[0] == 3
    assert con.execute("select count(*) from raw.holidays").fetchone()[0] == 3


def test_fingerprint_changes_with_content(raw_dir, tmp_path):
    p = raw_dir / "static.parquet"
    before = file_fingerprint(p)
    pd.read_parquet(p).head(5).to_parquet(p)
    assert file_fingerprint(p) != before
