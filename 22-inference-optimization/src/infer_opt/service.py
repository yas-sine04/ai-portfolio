"""Service de classification des critiques : ONNX Runtime + tokeniseur Rust, sans PyTorch ni transformers.

Il ne dépend que de numpy, onnxruntime, tokenizers et FastAPI : c'est ce qui rend l'image légère.
Le dossier du modèle contient `modele.onnx`, `tokenizer.json` et `service.json` (troncature, variante).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/srv/model"))


class Classifier:
    def __init__(self, model_dir: Path, threads: int | None = None):
        meta = json.loads((model_dir / "service.json").read_text())
        self.max_len, self.variant = int(meta["max_len"]), meta["variante"]
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.max_len)
        self.tok.enable_padding(pad_id=int(meta["pad_id"]), pad_token=meta["pad_token"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or int(os.environ.get("ORT_THREADS", os.cpu_count() or 1))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_dir / "modele.onnx"), so, providers=["CPUExecutionProvider"])

    def encode(self, texts: list[str]) -> dict[str, np.ndarray]:
        enc = self.tok.encode_batch(texts)
        return {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}

    def proba(self, texts: list[str]) -> np.ndarray:
        """Une critique à la fois. En INT8 dynamique, l'échelle des activations est calculée sur tout le lot :
        groupées, deux critiques changent la réponse l'une de l'autre. Seule, une critique reçoit toujours la
        même réponse, et grouper ne fait pas gagner de débit sur CPU (padding, voir le README)."""
        logits = np.concatenate([self.sess.run(["logits"], self.encode([t]))[0] for t in texts])
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e[:, 1] / e.sum(axis=1)


class Requete(BaseModel):
    textes: list[str] = Field(min_length=1, max_length=64)


def create_app(model_dir: Path = MODEL_DIR) -> FastAPI:
    clf = Classifier(model_dir)
    app = FastAPI(title="Sentiment des critiques (ONNX Runtime)")

    @app.get("/health")
    def health() -> dict:
        return {"statut": "ok", "variante": clf.variant, "max_len": clf.max_len}

    @app.post("/predict")
    def predict(req: Requete) -> dict:
        t = time.perf_counter()
        p = clf.proba(req.textes)
        return {"probabilite_positive": [round(float(x), 4) for x in p],
                "sentiment": ["positif" if x >= 0.5 else "négatif" for x in p],
                "duree_ms": round((time.perf_counter() - t) * 1000, 2)}

    return app


if os.environ.get("MODEL_DIR"):          # uvicorn service:app dans l'image
    app = create_app()
