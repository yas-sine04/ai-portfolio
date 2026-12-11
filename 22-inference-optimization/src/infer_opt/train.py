"""Affinage de DistilCamemBERT sur les critiques d'entraînement (CPU, une époque, padding dynamique)."""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import config, data


def batches(texts: list[str], labels: np.ndarray, size: int, rng: np.random.Generator, pool: int = 50):
    """Lots de longueurs voisines : on trie par longueur des paquets de `pool` lots tirés au hasard, puis on
    mélange les lots. Avec des lots purement aléatoires, 9 sur 10 contiendraient une critique de plus de
    256 tokens et seraient complétés jusque-là ; ici, chaque lot est complété jusqu'à sa plus longue critique."""
    lengths = np.array([len(t) for t in texts])
    order = rng.permutation(len(texts))
    groups = []
    for i in range(0, len(order), size * pool):
        chunk = order[i:i + size * pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        groups += [chunk[j:j + size] for j in range(0, len(chunk), size)]
    for g in rng.permutation(len(groups)):
        idx = groups[g]
        yield [texts[j] for j in idx], torch.tensor(labels[idx], dtype=torch.long)


@torch.inference_mode()
def predict_proba(model, tok, texts: list[str], max_len: int = config.MAX_LEN, batch: int = 64) -> np.ndarray:
    """Probabilité de la classe positive ; les critiques sont triées par longueur pour limiter le padding."""
    model.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.empty(len(texts), dtype=np.float32)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out[idx] = torch.softmax(model(**enc).logits, dim=-1)[:, 1].numpy()
    return out


def run(max_steps: int | None = None, log=print) -> dict:
    torch.manual_seed(config.SEED)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(config.BASE_MODEL, num_labels=2)
    tr = data.train()
    texts, labels = tr["texte"].tolist(), tr["etiquette"].to_numpy()
    steps = math.ceil(len(texts) / config.BATCH) * config.EPOCHS
    if max_steps:
        steps = min(steps, max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(config.WARMUP * steps), steps)
    rng = np.random.default_rng(config.SEED)
    model.train()
    step, t0, losses = 0, time.time(), []
    for _ in range(config.EPOCHS):
        for x, y in batches(texts, labels, config.BATCH, rng):
            enc = tok(x, padding=True, truncation=True, max_length=config.MAX_LEN, return_tensors="pt")
            loss = model(**enc, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 100 == 0 or step == steps or (max_steps and step % 10 == 0):
                log(f"pas {step}/{steps} : perte moyenne {np.mean(losses[-100:]):.4f} ({time.time() - t0:.0f} s)")
            if step >= steps:
                break
    duration = time.time() - t0
    dv = data.dev()
    acc = float(((predict_proba(model, tok, dv["texte"].tolist()) >= 0.5) == dv["etiquette"]).mean())
    out = {"modele_de_base": config.BASE_MODEL, "critiques": len(texts), "pas": step, "duree_s": round(duration),
           "exactitude_validation": acc, "max_len": config.MAX_LEN}
    log(f"exactitude de validation : {acc:.4f}")
    if max_steps is None:
        dest = config.WORK / "pytorch-fp32"
        model.save_pretrained(dest)
        tok.save_pretrained(dest)
        (config.REPORTS / "entrainement.json").write_text(json.dumps(out, indent=1))
    return out
