import numpy as np
import torch

from infer_opt import config, data, evaluate, export


def test_onnx_matches_pytorch_for_any_batch_and_length(tiny):
    p = export.paths(tiny["tmp"] / "work")
    export.to_onnx(tiny["model"], tiny["tok"], p["brut"])
    sess = export.session(p["brut"], threads=1)
    for texts in (["film super"], ["film nul " * 20, "beau", "histoire drôle musique triste fin"]):
        enc = tiny["tok"](texts, padding=True, return_tensors="pt")
        with torch.inference_mode():
            ref = tiny["model"](**enc).logits.numpy()
        got = sess.run(["logits"], {k: enc[k].numpy().astype(np.int64) for k in export.INPUTS})[0]
        assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-4


def test_build_produces_all_variants_and_quantized_files_are_smaller(tiny):
    p = export.build(tiny["dir"], data.dev()["texte"].tolist()[:32], root=tiny["tmp"] / "work", log=lambda s: None)
    check = export.verify(tiny["dir"], p, data.dev()["texte"].tolist()[:16])
    assert check["onnx-fp32"]["ecart_max_logits"] < 1e-4                       # fusions sans perte
    assert p["onnx-int8-dyn"].stat().st_size < p["onnx-fp32"].stat().st_size
    texts = data.dev()["texte"].tolist()[:50]
    probs = {v: evaluate.probabilities(v, texts) for v in config.VARIANTS}
    for v, pr in probs.items():
        assert pr.shape == (50,) and np.all((pr >= 0) & (pr <= 1)), v
    assert np.abs(probs["onnx-fp32"] - probs["pytorch-fp32"]).max() < 1e-4
