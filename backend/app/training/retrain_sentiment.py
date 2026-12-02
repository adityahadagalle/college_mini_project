"""Reproducible DistilBERT 3-class sentiment training on Amazon Reviews 2023 + SST-5.

Trains systematically across configurations on GPU with FP16 mixed precision,
dynamic padding, class-weighted loss, early stopping on validation Macro F1,
and exports the best checkpoint + validation logits for temperature scaling.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

SEED = 42
BASE_MODEL = "distilbert-base-uncased"
DATA_DIR = Path("data/processed_sentiment")
BEST_MODEL_DIR = Path("models/sentiment_distilbert_v2_amazon_sst")
EXP_ROOT = Path("models/experiments_distilbert")

ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


class TokenizedSentimentDataset(Dataset):
    """Pre-tokenized dataset for dynamic padding with DataCollatorWithPadding."""

    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any, max_length: int = 256) -> None:
        texts = [r["text"] for r in rows]
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = [int(r["label"]) for r in rows]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(out.logits, labels)
        total_loss += loss.item() * labels.size(0)
        all_logits.append(out.logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds = np.argmax(logits_arr, axis=1)

    metrics = {
        "loss": round(total_loss / len(labels_arr), 4),
        "accuracy": round(float(accuracy_score(labels_arr, preds)), 4),
        "macro_f1": round(float(f1_score(labels_arr, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(labels_arr, preds, average="weighted")), 4),
        "macro_precision": round(float(precision_score(labels_arr, preds, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(labels_arr, preds, average="macro", zero_division=0)), 4),
        "per_class_f1": {
            ID2LABEL[i]: round(float(v), 4)
            for i, v in enumerate(f1_score(labels_arr, preds, average=None, labels=[0, 1, 2]))
        },
    }
    return metrics, logits_arr, labels_arr


def run_experiment(
    exp_name: str,
    lr: float,
    epochs: int,
    label_smoothing: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
    train_ds: Dataset,
    val_ds: Dataset,
    collator: DataCollatorWithPadding,
    class_weights: torch.Tensor,
    tokenizer: Any,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(SEED)
    out_dir = EXP_ROOT / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = (len(train_loader) // grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, Any] = {}
    best_val_logits: np.ndarray | None = None
    best_val_labels: np.ndarray | None = None
    history: List[Dict[str, Any]] = []
    patience_counter = 0
    patience = 2

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(out.logits, labels) / grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum * labels.size(0)

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        train_loss = round(running_loss / len(train_ds), 4)
        val_metrics, val_logits, val_labels = evaluate_loader(model, val_loader, device, criterion)
        row_log = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row_log)
        print(
            f"[{exp_name}] Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | val_acc={val_metrics['accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | per_class={val_metrics['per_class_f1']}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_logits = val_logits
            best_val_labels = val_labels
            patience_counter = 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[{exp_name}] Early stopping triggered at epoch {epoch}.")
                break

    elapsed_s = round(time.time() - t0, 2)
    assert best_val_logits is not None and best_val_labels is not None
    np.savez(out_dir / "val_logits.npz", logits=best_val_logits, labels=best_val_labels)

    summary = {
        "exp_name": exp_name,
        "base_model": BASE_MODEL,
        "lr": lr,
        "epochs_configured": epochs,
        "best_epoch": best_epoch,
        "label_smoothing": label_smoothing,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "max_length": max_length,
        "fp16": device.type == "cuda",
        "seed": SEED,
        "elapsed_seconds": elapsed_s,
        "best_val_metrics": best_val_metrics,
        "history": history,
    }
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")

    counts = Counter(int(r["label"]) for r in train_rows)
    total = sum(counts.values())
    class_weights = torch.tensor([total / (3.0 * counts[i]) for i in range(3)], dtype=torch.float32)
    print(f"Train size={len(train_rows)}, Val size={len(val_rows)}, Class weights={class_weights.tolist()}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    max_length = 256
    train_ds = TokenizedSentimentDataset(train_rows, tokenizer, max_length=max_length)
    val_ds = TokenizedSentimentDataset(val_rows, tokenizer, max_length=max_length)

    configs = [
        {"exp_name": "exp1_lr2e5_ls005", "lr": 2e-5, "epochs": 4, "label_smoothing": 0.05},
        {"exp_name": "exp2_lr3e5_ls000", "lr": 3e-5, "epochs": 4, "label_smoothing": 0.0},
    ]

    results = []
    for cfg in configs:
        res = run_experiment(
            exp_name=cfg["exp_name"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            label_smoothing=cfg["label_smoothing"],
            batch_size=16,
            grad_accum=2,
            max_length=max_length,
            train_ds=train_ds,
            val_ds=val_ds,
            collator=collator,
            class_weights=class_weights,
            tokenizer=tokenizer,
            device=device,
        )
        results.append(res)

    best_exp = max(results, key=lambda x: x["best_val_metrics"]["macro_f1"])
    print(f"Best experiment by Validation Macro F1: {best_exp['exp_name']} ({best_exp['best_val_metrics']['macro_f1']})")

    # Copy winning experiment into versioned BEST_MODEL_DIR
    import shutil
    if BEST_MODEL_DIR.exists():
        shutil.rmtree(BEST_MODEL_DIR)
    shutil.copytree(EXP_ROOT / best_exp["exp_name"], BEST_MODEL_DIR)
    with open(BEST_MODEL_DIR / "all_experiments.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved best checkpoint to {BEST_MODEL_DIR}")


if __name__ == "__main__":
    main()
