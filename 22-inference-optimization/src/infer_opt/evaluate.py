"""Exactitude de chaque variante, appariée contre la référence PyTorch FP32.

- validation (2 000 critiques) : chaque variante à chaque troncature, contre PyTorch FP32 à 256 tokens ;
- test (20 000 critiques) : mesure finale, une seule fois, après le choix écrit par `choisir` (choix.json) ;
- test tel que servi : la configuration retenue, une critique par appel comme dans le service. En INT8
  dynamique, l'échelle des activations est calculée sur tout le lot : la probabilité d'une critique dépend
  de ses voisines de lot. Aucun choix ne dépend de cette mesure.

Une configuration s'écrit « variante » à la troncature d'entraînement (256) et « variante@L » sinon.
"""
from __future__ import annotations

import json

import numpy as np

from . import baseline, config, data, export, stats, train


def probabilities(variant: str, texts: list[str], max_len: int = config.MAX_LEN, batch: int = 64) -> np.ndarray:
    model_dir = config.WORK / "pytorch-fp32"
    if variant == "tfidf":
        return baseline.predict_proba(baseline.load(), texts)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    if variant == "pytorch-fp32":
        import torch
        from transformers import AutoModelForSequenceClassification
        torch.set_num_threads(4)
        return train.predict_proba(AutoModelForSequenceClassification.from_pretrained(model_dir), tok, texts, max_len,
                                   batch=batch)
    return export.onnx_proba(export.session(export.paths()[variant]), tok, texts, max_len, batch=batch)


def compare(probs: dict[str, np.ndarray], y: np.ndarray, ref: str = "pytorch-fp32") -> dict:
    correct = {k: (p >= 0.5) == y for k, p in probs.items()}
    out = {}
    for k, p in probs.items():
        lo, hi = stats.bootstrap_accuracy(correct[k])
        row = {"exactitude": float(correct[k].mean()), "ic_bas": lo, "ic_haut": hi}
        if k != ref:
            row["contre_reference"] = stats.paired_difference(correct[k], correct[ref])
            row["accord_decisions"] = float(((p >= 0.5) == (probs[ref] >= 0.5)).mean())
            row["ecart_moyen_proba"] = float(np.abs(p - probs[ref]).mean())
        out[k] = row
    return out


def key(variant: str, max_len: int) -> str:
    return variant if max_len == config.MAX_LEN or variant == "tfidf" else f"{variant}@{max_len}"


def parse(configuration: str) -> tuple[str, int]:
    variant, _, max_len = configuration.partition("@")
    return variant, int(max_len) if max_len else config.MAX_LEN


def dev(log=print) -> dict:
    d = data.dev()
    texts, y = d["texte"].tolist(), d["etiquette"].to_numpy()
    probs = {}
    for c in ["tfidf", *(key(v, m) for v in config.VARIANTS for m in config.TRUNCATIONS)]:
        variant, max_len = parse(c)
        probs[c] = probabilities(variant, texts, max_len)
        log(f"validation {c:20s} exactitude {((probs[c] >= 0.5) == y).mean():.4f}")
    out = {"n": len(y), "configurations": compare(probs, y)}
    (config.REPORTS / "validation.json").write_text(json.dumps(out, indent=1))
    return out


def test(log=print) -> dict:
    """Les variantes à 256 tokens, la base TF-IDF et la configuration retenue sur la validation."""
    path = config.REPORTS / "choix.json"
    if not path.exists():
        raise SystemExit("aucun choix enregistré : lancer `validation`, `bench` puis `choisir` avant le test")
    chosen = json.loads(path.read_text())["choix"]["configuration"]
    configurations = ["tfidf", *config.VARIANTS]
    if chosen not in configurations:
        configurations.append(chosen)
    d = data.test()
    texts, y = d["texte"].tolist(), d["etiquette"].to_numpy()
    probs = {}
    for c in configurations:
        variant, max_len = parse(c)
        probs[c] = probabilities(variant, texts, max_len)
        np.save(config.WORK / f"proba_test_{c}.npy", probs[c])
        log(f"test {c:20s} exactitude {((probs[c] >= 0.5) == y).mean():.4f}")
    out = {"n": len(y), "choix": chosen, "configurations": compare(probs, y)}
    (config.REPORTS / "test.json").write_text(json.dumps(out, indent=1))
    return out


def served(log=print) -> dict:
    """La configuration retenue sur le test, une critique par appel (comme le service), après `test`."""
    chosen = json.loads((config.REPORTS / "test.json").read_text())["choix"]
    d = data.test()
    texts, y = d["texte"].tolist(), d["etiquette"].to_numpy()
    variant, max_len = parse(chosen)
    one = probabilities(variant, texts, max_len, batch=1)
    batched = np.load(config.WORK / f"proba_test_{chosen}.npy")
    ref = np.load(config.WORK / "proba_test_pytorch-fp32.npy")
    correct = (one >= 0.5) == y
    lo, hi = stats.bootstrap_accuracy(correct)
    out = {"n": len(y), "configuration": chosen, "exactitude_une_a_une": float(correct.mean()), "ic_bas": lo,
           "ic_haut": hi, "exactitude_lots_64": float(((batched >= 0.5) == y).mean()),
           "contre_reference": stats.paired_difference(correct, (ref >= 0.5) == y),
           "contre_lots_64": stats.paired_difference(correct, (batched >= 0.5) == y),
           "accord_decisions_lots_64": float(((one >= 0.5) == (batched >= 0.5)).mean()),
           "ecart_max_proba_lots_64": float(np.abs(one - batched).max())}
    (config.REPORTS / "test_service.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1, ensure_ascii=False))
    return out
