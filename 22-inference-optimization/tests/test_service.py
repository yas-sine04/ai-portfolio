import numpy as np
from fastapi.testclient import TestClient

from infer_opt import data, evaluate, export, service


def test_service_matches_the_offline_pipeline(tiny):
    export.build(tiny["dir"], data.dev()["texte"].tolist()[:32], log=lambda s: None)
    build = export.package("onnx-int8-dyn", max_len=64, dest=tiny["tmp"] / "build")
    clf = service.Classifier(build / "model", threads=1)
    texts = data.dev()["texte"].tolist()[:40] + ["film " * 200]                  # une critique tronquée
    enc = clf.encode(texts)
    ref = tiny["tok"](texts, padding=True, truncation=True, max_length=64, return_tensors="np")
    assert np.array_equal(enc["input_ids"], ref["input_ids"])                 # tokeniseur Rust = transformers
    assert np.array_equal(enc["attention_mask"], ref["attention_mask"])
    offline = evaluate.probabilities("onnx-int8-dyn", texts, max_len=64, batch=1)
    p = clf.proba(texts)
    assert np.abs(p - offline).max() < 1e-5
    assert np.array_equal(clf.proba(texts[5:6]), p[5:6])            # la réponse ne dépend pas des voisines
    client = TestClient(service.create_app(build / "model"))
    r = client.post("/predict", json={"textes": texts[:3]})
    assert r.status_code == 200 and len(r.json()["sentiment"]) == 3
    assert client.post("/predict", json={"textes": []}).status_code == 422
