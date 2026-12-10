import pandas as pd
import pytest

from mlplatform import events
from mlplatform.storage import Store


def _roundtrip(store: Store) -> None:
    store.put_bytes("a/b.txt", b"bonjour")
    store.put_parquet(pd.DataFrame({"x": [1, 2]}), "a/c.parquet")
    assert store.get_bytes("a/b.txt") == b"bonjour"
    assert store.read_parquet("a/c.parquet")["x"].tolist() == [1, 2]
    assert store.list("a/") == ["a/b.txt", "a/c.parquet"]
    assert store.exists("a/b.txt") and not store.exists("a/zz")
    store.delete("a/b.txt")
    assert store.list("a/") == ["a/c.parquet"]


def test_local_store_roundtrip(tmp_path):
    _roundtrip(Store(f"file://{tmp_path}"))


def test_s3_store_roundtrip_and_event_log(monkeypatch):
    moto = pytest.importorskip("moto")
    import boto3
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="evenements")
        store = Store("s3://evenements")
        _roundtrip(store)
        log = events.EventLog(store, flush_n=3, flush_s=60)
        log.add("predictions", [{"id": f"p{i}", "pickup_datetime": pd.Timestamp("2024-04-20 10:00"),
                                 "prediction_min": 10.0} for i in range(3)])      # lot plein : écrit tout de suite
        log.add("retours", [{"id": "p1", "duree_reelle_min": 12.0}])
        log.close()                                                              # dernier lot écrit à l'arrêt
        df = events.labelled(store)
        assert log.written == {"predictions": 3, "retours": 1}
        assert df["id"].tolist() == ["p1"] and df["duration_min"].tolist() == [12.0]


def test_event_log_keeps_batches_when_storage_fails(tmp_path):
    class Broken(Store):
        def put_parquet(self, df, key):
            raise ConnectionError("stockage indisponible")
    log = events.EventLog(Broken(f"file://{tmp_path}"), flush_n=100, flush_s=60)
    log.add("predictions", [{"id": "a"}])
    assert log.flush() == 0 and log.failures == 1
    assert log.buffers["predictions"] == [{"id": "a"}]        # rien de perdu : réessayé au prochain lot
