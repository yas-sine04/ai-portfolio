import pytest

from infer_opt import choice, config, evaluate


def _inputs(configurations: dict[str, tuple[float, float | None, float]]):
    """configuration -> (exactitude, borne basse contre la référence ou None, p95 en ms)."""
    validation = {"n": 2000, "configurations": {}}
    latency = []
    for c, (acc, low, p95) in configurations.items():
        row = {"exactitude": acc}
        if low is not None:
            row["contre_reference"] = {"ic_bas": low}
        validation["configurations"][c] = row
        variant, max_len = evaluate.parse(c)
        latency.append({"variante": variant, "max_len": max_len, "fils": 4, "lot": 1, "p95_ms": p95})
        latency.append({"variante": variant, "max_len": max_len, "fils": 1, "lot": 1, "p95_ms": p95 / 10})
    return validation, latency


def test_choice_takes_the_fastest_non_inferior_configuration():
    validation, latency = _inputs({
        "tfidf": (0.93, -0.03, 1.0),                    # la plus rapide, mais pas candidate
        "pytorch-fp32": (0.96, None, 60.0),
        "onnx-int8-dyn": (0.958, -0.004, 20.0),
        "onnx-int8-dyn@128": (0.94, -0.03, 10.0),       # plus rapide, mais au-delà du seuil de 0,5 point
    })
    out = choice.choose(validation, latency)
    assert out["choix"]["configuration"] == "onnx-int8-dyn" and out["choix"]["max_len"] == config.MAX_LEN
    assert [r["configuration"] for r in out["candidats"]] == ["onnx-int8-dyn@128", "onnx-int8-dyn", "pytorch-fp32"]
    assert [r["eligible"] for r in out["candidats"]] == [False, True, True]


def test_choice_falls_back_to_the_reference_and_needs_every_latency():
    validation, latency = _inputs({"pytorch-fp32": (0.96, None, 60.0), "onnx-int8-stat": (0.95, -0.006, 15.0)})
    assert choice.choose(validation, latency)["choix"]["configuration"] == "pytorch-fp32"
    with pytest.raises(SystemExit, match="latence manquante"):
        choice.choose(validation, [r for r in latency if r["variante"] != "onnx-int8-stat"])


def test_final_test_refuses_to_run_before_the_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    with pytest.raises(SystemExit, match="aucun choix"):
        evaluate.test()
