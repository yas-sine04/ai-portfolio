"""Export ONNX du modèle affiné, optimisation du graphe et quantification INT8 (dynamique et statique).

Chaque fichier produit est vérifié contre PyTorch sur les mêmes critiques : écart maximal des logits
pour le FP32, accord des décisions pour l'INT8.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.optimizer import optimize_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config, data

INPUTS = ["input_ids", "attention_mask"]


def to_onnx(model, tok, dest: Path) -> Path:
    """Export avec axes dynamiques (lot et longueur) ; opset 17."""
    model.eval()
    enc = tok(["Un film magnifique.", "Une critique un peu plus longue pour fixer deux longueurs."],
              padding=True, return_tensors="pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"]), str(dest), input_names=INPUTS,
                          output_names=["logits"], opset_version=17, dynamo=False,
                          dynamic_axes={"input_ids": {0: "lot", 1: "longueur"},
                                        "attention_mask": {0: "lot", 1: "longueur"}, "logits": {0: "lot"}})
    return dest


def optimize(src: Path, dest: Path, model_config) -> Path:
    """Fusions propres aux transformeurs (attention, LayerNorm, GELU), puis enregistrement."""
    opt = optimize_model(str(src), model_type="bert", num_heads=model_config.num_attention_heads,
                         hidden_size=model_config.hidden_size, opt_level=1)
    opt.save_model_to_file(str(dest))
    return dest


class Calibration(CalibrationDataReader):
    def __init__(self, tok, texts: list[str], batch: int = 16):
        self.items = []
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=config.MAX_LEN, return_tensors="np")
            self.items.append({k: enc[k].astype(np.int64) for k in INPUTS})
        self.it = iter(self.items)

    def get_next(self):
        return next(self.it, None)

    def rewind(self):
        self.it = iter(self.items)


def session(path: Path, threads: int = 4) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def onnx_proba(sess: ort.InferenceSession, tok, texts: list[str], max_len: int = config.MAX_LEN,
               batch: int = 64) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    out = np.empty(len(texts), dtype=np.float32)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        logits = sess.run(["logits"], {k: enc[k].astype(np.int64) for k in INPUTS})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        out[idx] = e[:, 1] / e.sum(axis=1)
    return out


def paths(root: Path = None) -> dict[str, Path]:
    root = root or config.WORK
    return {"brut": root / "onnx" / "modele.onnx", "onnx-fp32": root / "onnx" / "modele-opt.onnx",
            "pre": root / "onnx" / "modele-pre.onnx", "onnx-int8-dyn": root / "onnx" / "modele-int8-dyn.onnx",
            "onnx-int8-stat": root / "onnx" / "modele-int8-stat.onnx"}


def build(model_dir: Path, calib_texts: list[str], root: Path | None = None, log=print) -> dict[str, Path]:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    p = paths(root)
    to_onnx(model, tok, p["brut"])
    optimize(p["brut"], p["onnx-fp32"], model.config)
    quant_pre_process(str(p["brut"]), str(p["pre"]), skip_symbolic_shape=False)
    quantize_dynamic(str(p["pre"]), str(p["onnx-int8-dyn"]), weight_type=QuantType.QInt8, per_channel=True)
    quantize_static(str(p["pre"]), str(p["onnx-int8-stat"]), Calibration(tok, calib_texts),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["MatMul"])
    for k in ("onnx-fp32", "onnx-int8-dyn", "onnx-int8-stat"):
        log(f"{k} : {p[k].stat().st_size / 1e6:.1f} Mo")
    return p


def verify(model_dir: Path, p: dict[str, Path], texts: list[str]) -> dict:
    """Écart des logits FP32 et accord des décisions entre PyTorch et chaque fichier ONNX."""
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    enc = tok(texts, padding=True, truncation=True, max_length=config.MAX_LEN, return_tensors="pt")
    with torch.inference_mode():
        ref = model(**enc).logits.numpy()
    out = {}
    for k in ("onnx-fp32", "onnx-int8-dyn", "onnx-int8-stat"):
        logits = session(p[k]).run(["logits"], {i: enc[i].numpy().astype(np.int64) for i in INPUTS})[0]
        out[k] = {"ecart_max_logits": float(np.abs(logits - ref).max()),
                  "accord_decisions": float((logits.argmax(1) == ref.argmax(1)).mean())}
    return out


def run(log=print) -> dict:
    model_dir = config.WORK / "pytorch-fp32"
    dv = data.dev()
    p = build(model_dir, dv["texte"].tolist()[:config.CALIBRATION_N], log=log)
    check = verify(model_dir, p, dv["texte"].tolist()[-64:])
    sizes = {k: p[k].stat().st_size for k in ("onnx-fp32", "onnx-int8-dyn", "onnx-int8-stat")}
    sizes["pytorch-fp32"] = (model_dir / "model.safetensors").stat().st_size
    out = {"verification": check, "taille_octets": sizes}
    (config.REPORTS / "export.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1))
    return out


def package(variant: str, max_len: int, dest: Path | None = None) -> Path:
    """Contexte de l'image du service : modèle ONNX choisi, tokeniseur, métadonnées, code du service."""
    import shutil
    dest = dest or config.PROJECT / "serving" / "build"
    model_dir = config.WORK / "pytorch-fp32"
    tok = AutoTokenizer.from_pretrained(model_dir)
    (dest / "model").mkdir(parents=True, exist_ok=True)
    shutil.copy(paths()[variant], dest / "model" / "modele.onnx")
    tok.backend_tokenizer.save(str(dest / "model" / "tokenizer.json"))
    (dest / "model" / "service.json").write_text(json.dumps(
        {"variante": variant, "max_len": max_len, "pad_id": tok.pad_token_id, "pad_token": tok.pad_token}))
    shutil.copy(Path(__file__).with_name("service.py"), dest / "service.py")
    shutil.copy(config.PROJECT / "serving" / "requirements.txt", dest / "requirements.txt")
    return dest
