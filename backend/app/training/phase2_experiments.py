"""Phase 4 & Phase 5: Controlled training experiments and architecture comparison.

Runs controlled experiments on data/processed_sentiment_v2:
Phase 4 (DistilBERT strategies):
  1. p2_distilbert_src_bal   : Source-aware 50/50 sampler + class-weighted CE (lr=2e-5, ls=0.05)
  2. p2_distilbert_focal     : Source-aware 50/50 sampler + class-weighted Focal Loss (gamma=1.5)
  3. p2_distilbert_lr3e5_ls0 : Source-aware 50/50 sampler + class-weighted CE (lr=3e-5, ls=0.0)
Phase 5 (Architecture comparison):
  4. p2_roberta_base         : roberta-base (fp16, bs=8, accum=4, lr=2e-5, ls=0.05)
  5. p2_deberta_v3_small     : microsoft/deberta-v3-small (fp16, bs=8, accum=4, lr=3e-5, ls=0.05)

All checkpoints are selected strictly by Validation Macro F1.
"""

from __future__ import annotations

import gc
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

SEED = 42
DATA_DIR = Path("data/processed_sentiment_v2")
EXP_ROOT = Path("models/phase2_experiments")
ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 1.5) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


class TokenizedDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any, max_length: int = 256) -> None:
        enc = tokenizer([r["text"] for r in rows], truncation=True, max_length=max_length, padding=False)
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


def make_source_balanced_sampler(rows: List[Dict[str, Any]]) -> WeightedRandomSampler:
    """50/50 source-balanced sampling between SST-5 and Amazon Reviews 2023."""
    is_sst = [r["source"] == "sst5" for r in rows]
    n_sst = sum(is_sst)
    n_amz = len(rows) - n_sst
    w_sst = 1.0 / max(n_sst, 1)
    w_amz = 1.0 / max(n_amz, 1)
    weights = [w_sst if s else w_amz for s in is_sst]
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    val_rows: List[Dict[str, Any]],
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds = np.argmax(logits_arr, axis=1)

    sst_mask = np.array([r["source"] == "sst5" for r in val_rows])
    amz_mask = ~sst_mask

    per_cls = f1_score(labels_arr, preds, average=None, labels=[0, 1, 2])
    metrics = {
        "val_loss": round(total_loss / len(labels_arr), 4),
        "val_acc": round(float(accuracy_score(labels_arr, preds)), 4),
        "val_macro_f1": round(float(f1_score(labels_arr, preds, average="macro")), 4),
        "val_sst_macro_f1": round(float(f1_score(labels_arr[sst_mask], preds[sst_mask], average="macro")), 4),
        "val_amz_macro_f1": round(float(f1_score(labels_arr[amz_mask], preds[amz_mask], average="macro")), 4),
        "per_class_f1": {ID2LABEL[i]: round(float(per_cls[i]), 4) for i in range(3)},
    }
    return metrics, logits_arr, labels_arr


def run_single_experiment(
    cfg: Dict[str, Any],
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    class_weights: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    set_seed(SEED)
    exp_name = cfg["exp_name"]
    out_dir = EXP_ROOT / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_ds = TokenizedDataset(train_rows, tokenizer, max_length=cfg["max_length"])
    val_ds = TokenizedDataset(val_rows, tokenizer, max_length=cfg["max_length"])

    if cfg.get("source_balanced", True):
        sampler = make_source_balanced_sampler(train_rows)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, collate_fn=collator)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)
    if cfg.get("grad_checkpointing", False) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if cfg["loss_type"] == "focal":
        criterion: nn.Module = FocalLoss(weight=class_weights.to(device), gamma=cfg.get("focal_gamma", 1.5))
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=cfg["label_smoothing"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total_steps = (len(train_loader) // cfg["grad_accum"]) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    amp_dtype = torch.bfloat16 if cfg.get("use_bf16", False) else torch.float16
    use_amp = (device.type == "cuda") and (not cfg.get("force_fp32", False))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not cfg.get("use_bf16", False)))

    best_f1 = -1.0
    best_epoch = 0
    best_metrics: Dict[str, Any] = {}
    best_logits: np.ndarray | None = None
    best_labels: np.ndarray | None = None
    history = []
    patience_cnt = 0
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels) / cfg["grad_accum"]
            scaler.scale(loss).backward()
            running_loss += loss.item() * cfg["grad_accum"] * labels.size(0)

            if step % cfg["grad_accum"] == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        train_loss = round(running_loss / len(train_ds), 4)
        val_metrics, val_logits, val_labels = evaluate_val(model, val_loader, val_rows, device, criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
        print(
            f"[{exp_name}] Ep {epoch}/{cfg['epochs']} | tr_loss={train_loss:.4f} | "
            f"val_macro_f1={val_metrics['val_macro_f1']:.4f} (SST={val_metrics['val_sst_macro_f1']:.4f}, "
            f"AMZ={val_metrics['val_amz_macro_f1']:.4f}) | per_cls={val_metrics['per_class_f1']}"
        )

        if val_metrics["val_macro_f1"] > best_f1:
            best_f1 = val_metrics["val_macro_f1"]
            best_epoch = epoch
            best_metrics = val_metrics
            best_logits = val_logits
            best_labels = val_labels
            patience_cnt = 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        else:
            patience_cnt += 1
            if patience_cnt >= 2:
                print(f"[{exp_name}] Early stopping at epoch {epoch}.")
                break

    elapsed_s = round(time.time() - t0, 2)
    assert best_logits is not None and best_labels is not None
    np.savez(out_dir / "val_logits.npz", logits=best_logits, labels=best_labels)

    summary = {**cfg, "best_epoch": best_epoch, "elapsed_seconds": elapsed_s, "best_val_metrics": best_metrics, "history": history}
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")

    counts = Counter(int(r["label"]) for r in train_rows)
    total = sum(counts.values())
    class_weights = torch.tensor([total / (3.0 * counts[i]) for i in range(3)], dtype=torch.float32)

    experiments = [
        {
            "exp_name": "p2_distilbert_src_bal",
            "model_name": "distilbert-base-uncased",
            "loss_type": "ce",
            "label_smoothing": 0.05,
            "lr": 2e-5,
            "epochs": 4,
            "batch_size": 16,
            "grad_accum": 2,
            "max_length": 256,
            "source_balanced": True,
            "grad_checkpointing": False,
        },
        {
            "exp_name": "p2_distilbert_focal",
            "model_name": "distilbert-base-uncased",
            "loss_type": "focal",
            "focal_gamma": 1.5,
            "label_smoothing": 0.0,
            "lr": 2e-5,
            "epochs": 4,
            "batch_size": 16,
            "grad_accum": 2,
            "max_length": 256,
            "source_balanced": True,
            "grad_checkpointing": False,
        },
        {
            "exp_name": "p2_roberta_base",
            "model_name": "roberta-base",
            "loss_type": "ce",
            "label_smoothing": 0.05,
            "lr": 2e-5,
            "epochs": 3,
            "batch_size": 8,
            "grad_accum": 4,
            "max_length": 192,
            "source_balanced": True,
            "grad_checkpointing": False,
        },
        {
            "exp_name": "p2_deberta_v3_small",
            "model_name": "microsoft/deberta-v3-small",
            "loss_type": "ce",
            "label_smoothing": 0.05,
            "lr": 3e-5,
            "epochs": 3,
            "batch_size": 8,
            "grad_accum": 4,
            "max_length": 160,
            "source_balanced": True,
            "grad_checkpointing": False,
            "force_fp32": True,
        },
    ]

    all_summaries = []
    for cfg in experiments:
        summary_path = EXP_ROOT / cfg["exp_name"] / "training_summary.json"
        if summary_path.exists():
            print(f"[{cfg['exp_name']}] Skipping already-completed experiment.")
            all_summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue
        try:
            s = run_single_experiment(cfg, train_rows, val_rows, class_weights, device)
            all_summaries.append(s)
        except Exception as exc:
            print(f"[{cfg['exp_name']}] FAILED: {type(exc).__name__}: {exc}")
            all_summaries.append({"exp_name": cfg["exp_name"], "status": "FAILED", "error": str(exc)})
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    with open(EXP_ROOT / "all_phase2_experiments.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print("All Phase 4 & Phase 5 experiments completed!")


if __name__ == "__main__":
    main()
