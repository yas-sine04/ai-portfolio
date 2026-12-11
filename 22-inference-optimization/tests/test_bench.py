import json

import pytest

from infer_opt import bench, config


def test_bench_keeps_each_measure_and_resumes_after_an_interruption(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    measured, crash = [], {"au": 3}

    def fake(variant, threads, batch, max_len=config.MAX_LEN, calls=None):
        measured.append((variant, threads, batch, max_len))
        if len(measured) == crash["au"]:
            raise RuntimeError("conteneur redémarré")
        return {"variante": variant, "fils": threads, "lot": batch, "max_len": max_len, "p50_ms": 1.0,
                "p95_ms": 2.0, "critiques_par_s": 1.0, "memoire_max_mo": 1.0}

    monkeypatch.setattr(bench, "run_isolated", fake)
    with pytest.raises(RuntimeError):
        bench.run(["tfidf"])                                    # 4 mesures prévues, coupure à la troisième
    assert len(json.loads((tmp_path / "latence.json").read_text())) == 2

    measured.clear()
    crash["au"] = None
    rows = bench.run(["tfidf"], resume=True)
    assert len(rows) == 4 and measured == [("tfidf", 4, 1, 256), ("tfidf", 4, 32, 256)]
