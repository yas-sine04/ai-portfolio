"""Fine-tuning LoRA de Qwen2.5-0.5B-Instruct sur les reçus d'entraînement (magasins absents du test).

Boucle d'entraînement explicite (pas de Trainer) : AdamW sur les seuls paramètres LoRA, accumulation
de gradients, échauffement puis décroissance linéaire du taux d'apprentissage, perte de validation
(reçus de dev) à chaque époque. Tourne sur CPU.

Usage : python -m ft.train
"""
from __future__ import annotations

import csv
import json
import math
import random
import time

import torch

from extract.data import load_samples, split

from .config import ADAPTER_DIR, BASE_MODEL, LORA, REPORTS_DIR, SEED, TRAIN
from .dataset import encode, usable


def load_base():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    return tok, model


def encode_all(tok, samples, max_len):
    enc = [encode(tok, s, max_len) for s in samples if usable(s)]
    kept = [e for e in enc if e is not None]
    return kept, len(enc) - len(kept)


@torch.no_grad()
def mean_loss(model, examples) -> float:
    model.eval()
    total, n = 0.0, 0
    for e in examples:
        ids = torch.tensor([e["input_ids"]])
        labels = torch.tensor([e["labels"]])
        out = model(input_ids=ids, labels=labels)
        k = int((labels != -100).sum())
        total, n = total + out.loss.item() * k, n + k
    model.train()
    return total / n


def main() -> dict:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(torch.get_num_threads())
    parts = split(load_samples())
    tok, model = load_base()
    train, dropped = encode_all(tok, parts["train"], TRAIN["max_len"])
    dev, _ = encode_all(tok, parts["dev"], TRAIN["max_len"])
    print(f"{len(train)} exemples d'entraînement ({dropped} trop longs écartés), {len(dev)} de validation")

    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"paramètres entraînés : {n_trainable / 1e6:.2f} M sur {n_total / 1e6:.0f} M ({n_trainable / n_total:.2%})")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    steps = TRAIN["epochs"] * math.ceil(len(train) / TRAIN["grad_accum"])  # un pas partiel en fin d'époque
    warmup = max(1, int(TRAIN["warmup_ratio"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (steps - s) / max(1, steps - warmup)))

    log = [{"step": 0, "epoch": 0, "train_loss": None, "dev_loss": mean_loss(model, dev), "elapsed_s": 0.0}]
    print(f"perte de validation initiale : {log[0]['dev_loss']:.4f}")
    t0, step, running = time.perf_counter(), 0, []
    model.train()
    for epoch in range(1, TRAIN["epochs"] + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        for i, idx in enumerate(order, start=1):
            e = train[idx]
            out = model(input_ids=torch.tensor([e["input_ids"]]), labels=torch.tensor([e["labels"]]))
            (out.loss / TRAIN["grad_accum"]).backward()
            running.append(out.loss.item())
            if i % TRAIN["grad_accum"] == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                log.append({"step": step, "epoch": epoch, "train_loss": sum(running) / len(running),
                            "dev_loss": None, "elapsed_s": round(time.perf_counter() - t0, 1)})
                running = []
                if step % 5 == 0:
                    print(f"époque {epoch} pas {step}/{steps} perte {log[-1]['train_loss']:.4f} "
                          f"({log[-1]['elapsed_s']:.0f} s)", flush=True)
        log[-1]["dev_loss"] = mean_loss(model, dev)
        print(f"fin de l'époque {epoch} : perte de validation {log[-1]['dev_loss']:.4f}", flush=True)

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)
    REPORTS_DIR.mkdir(exist_ok=True)
    with (REPORTS_DIR / "train_log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    summary = {"base_model": BASE_MODEL, "n_train": len(train), "n_dropped_too_long": dropped, "n_dev": len(dev),
               "trainable_params": n_trainable, "total_params": n_total, "steps": step, **TRAIN, "lora": LORA,
               "train_time_s": round(time.perf_counter() - t0, 1), "dev_loss_start": log[0]["dev_loss"],
               "dev_loss_end": log[-1]["dev_loss"]}
    (REPORTS_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
