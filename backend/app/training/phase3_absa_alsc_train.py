"""Phase 3 ABSA ALSC Fine-Tuning on MAMS-ATSA (train.xml -> val.xml selection -> test.xml eval).

Trains DeBERTa-v3-base-absa-v1.1 on MAMS-ATSA with class-weighted CE + label smoothing,
FP32/AMP-safe (no FP16 scaler unscale issues on DeBERTa-v3), gradient accumulation,
and evaluates on full MAMS test.xml + hard product-domain ABSA examples.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path("backend").resolve()))
from app.datasets.absa_dataset import ABSADatasetLoader, POLARITY_TO_ID

SEED = 42
OUT_DIR = Path("models/phase3_experiments/absa_alsc_v2")
REPORT_DIR = Path("reports/phase3")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ALSCDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str, int]], tokenizer: Any, max_length: int = 128) -> None:
        self.pairs = pairs
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        asp, txt, lbl = self.pairs[idx]
        return {"aspect": asp, "text": txt, "label": lbl}


def make_collate(tok: Any, max_length: int = 128):
    def _fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        enc = tok(
            [b["aspect"] for b in batch],
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc
    return _fn


def flatten_samples(samples: List[Any]) -> List[Tuple[str, str, int]]:
    out = []
    for s in samples:
        for a in s.aspects:
            out.append((a.term, s.text, POLARITY_TO_ID[a.polarity]))
    return out


@torch.no_grad()
def evaluate_alsc(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    preds, labels = [], []
    for batch in loader:
        enc = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**enc).logits.float()
        preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
        labels.extend(batch["labels"].tolist())
    acc = round(float(accuracy_score(labels, preds)), 4)
    macro_f1 = round(float(f1_score(labels, preds, average="macro")), 4)
    per_cls = f1_score(labels, preds, average=None, labels=[0, 1, 2])
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": {
            "NEGATIVE": round(float(per_cls[0]), 4),
            "NEUTRAL": round(float(per_cls[1]), 4),
            "POSITIVE": round(float(per_cls[2]), 4),
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
    }


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = ABSADatasetLoader("data/mams")
    tr_pairs = flatten_samples(loader.parse_xml(os.path.join("data/mams", "train.xml")))
    va_pairs = flatten_samples(loader.parse_xml(os.path.join("data/mams", "val.xml")))
    te_pairs = flatten_samples(loader.parse_xml(os.path.join("data/mams", "test.xml")))

    base_dir = Path("models/absa/alsc")
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    collate = make_collate(tok, max_length=128)
    tr_loader = DataLoader(ALSCDataset(tr_pairs, tok), batch_size=8, shuffle=True, collate_fn=collate)
    va_loader = DataLoader(ALSCDataset(va_pairs, tok), batch_size=32, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(ALSCDataset(te_pairs, tok), batch_size=32, shuffle=False, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(base_dir, local_files_only=True).to(device)
    base_test_m = evaluate_alsc(model, te_loader, device)
    print("Baseline ALSC MAMS Test:", base_test_m, flush=True)

    counts = Counter(p[2] for p in tr_pairs)
    total = sum(counts.values())
    w = torch.tensor([(total / (3.0 * counts[i])) ** 0.5 for i in range(3)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.01)
    epochs = 2
    grad_accum = 4
    total_steps = (len(tr_loader) // grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    best_val_f1 = -1.0
    best_epoch = 0
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(tr_loader, start=1):
            labels = batch.pop("labels").to(device)
            enc = {k: v.to(device) for k, v in batch.items()}
            logits = model(**enc).logits
            loss = criterion(logits, labels) / grad_accum
            loss.backward()
            running_loss += loss.item() * grad_accum * labels.size(0)
            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_m = evaluate_alsc(model, va_loader, device)
        tr_loss = round(running_loss / len(tr_pairs), 4)
        history.append({"epoch": ep, "train_loss": tr_loss, **val_m})
        print(f"[absa_alsc_v2] Ep {ep}/{epochs} | tr_loss={tr_loss:.4f} | val_acc={val_m['accuracy']} | val_macro_f1={val_m['macro_f1']}", flush=True)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = ep
            model.save_pretrained(OUT_DIR)
            tok.save_pretrained(OUT_DIR)

    best_model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(device)
    v2_test_m = evaluate_alsc(best_model, te_loader, device)
    print("v2 ALSC MAMS Test:", v2_test_m, flush=True)

    summary = {
        "dataset": {"train_aspects": len(tr_pairs), "val_aspects": len(va_pairs), "test_aspects": len(te_pairs)},
        "baseline_test": base_test_m,
        "v2_best_epoch": best_epoch,
        "elapsed_seconds": round(time.time() - t0, 2),
        "v2_history": history,
        "v2_test": v2_test_m,
    }
    (REPORT_DIR / "phase3_absa_alsc_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
