"""Phase 4 & 5: Controlled training experiments and architecture comparisons.

Supports:
- RTX 3050 4GB VRAM memory-efficient training (FP16, gradient accumulation,
  dynamic padding, gradient checkpointing).
- Controlled single-variable experiments (sampling, class weights, focal loss,
  label smoothing, LR, max_length, effective batch size, v2 dataset).
- Architecture comparison (distilbert-base-uncased, roberta-base, microsoft/deberta-v3-small).
- Per-source validation tracking (Amazon vs SST-5) and validation calibration metrics.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

SEED = 42
ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
LABEL2ID = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
EXP_ROOT = Path("models/phase2_experiments")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def head_tail_encode(tokenizer: Any, text: str, max_length: int) -> Tuple[List[int], List[int]]:
    """Encode text; if longer than max_length, keep 60% head + 40% tail tokens."""
    enc = tokenizer(text, truncation=False, padding=False)
    ids = enc["input_ids"]
    mask = enc["attention_mask"]
    if len(ids) <= max_length:
        return ids, mask
    # Preserve CLS (first) and SEP (last)
    budget = max_length - 2
    head_len = int(budget * 0.6)
    tail_len = budget - head_len
    new_ids = [ids[0]] + ids[1 : 1 + head_len] + ids[-1 - tail_len : -1] + [ids[-1]]
    new_mask = [1] * len(new_ids)
    return new_ids, new_mask


class SentimentDataset(Dataset):
    """Pre-tokenized dataset with optional head+tail truncation and dynamic padding."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 256,
        use_head_tail: bool = True,
    ) -> None:
        self.input_ids: List[List[int]] = []
        self.attention_mask: List[List[int]] = []
        self.labels: List[int] = [int(r["label"]) for r in rows]
        self.sources: List[str] = [str(r.get("source", "unknown")) for r in rows]

        if use_head_tail:
            for r in rows:
                ids, mask = head_tail_encode(tokenizer, r["text"], max_length)
                self.input_ids.append(ids)
                self.attention_mask.append(mask)
        else:
            enc = tokenizer([r["text"] for r in rows], truncation=True, max_length=max_length, padding=False)
            self.input_ids = enc["input_ids"]
            self.attention_mask = enc["attention_mask"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights and label smoothing."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal_term = (1.0 - pt) ** self.gamma
        return torch.mean(focal_term * ce_loss)


def compute_ece_brier_nll(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        mask = (confs >= bins[i]) & (confs <= bins[i + 1]) if i == 0 else (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    one_hot = np.eye(3)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    eps = 1e-12
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(n), labels], eps, 1.0))))
    return {"ece": round(ece, 4), "brier": round(brier, 4), "nll": round(nll, 4)}


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    e = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    def nll(temp: float) -> float:
        return float(F.cross_entropy(logits_t / temp, labels_t).item())

    res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return round(float(res.x), 4)


def build_sampler(rows: List[Dict[str, Any]], mode: str) -> Optional[WeightedRandomSampler]:
    """Build sampling weights for 'none', 'source_balanced', or 'domain_class_balanced'."""
    if mode == "none":
        return None
    # Group source into 'sst5' vs 'amazon'
    groups = ["sst5" if r.get("source") == "sst5" else "amazon" for r in rows]
    if mode == "source_balanced":
        grp_counts = Counter(groups)
        weights = [1.0 / grp_counts[g] for g in groups]
    elif mode == "domain_class_balanced":
        pair_counts = Counter((g, int(r["label"])) for g, r in zip(groups, rows))
        weights = [1.0 / pair_counts[(g, int(r["label"]))] for g, r in zip(groups, rows)]
    else:
        raise ValueError(f"Unknown sampler mode: {mode}")
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(rows), replacement=True)


def compute_metrics_dict(logits: np.ndarray, labels: np.ndarray, sources: List[str]) -> Dict[str, Any]:
    preds = np.argmax(logits, axis=1)
    per_cls = f1_score(labels, preds, average=None, labels=[0, 1, 2], zero_division=0)
    out: Dict[str, Any] = {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(labels, preds, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(labels, preds, average="macro", zero_division=0)), 4),
        "per_class_f1": {ID2LABEL[i]: round(float(per_cls[i]), 4) for i in range(3)},
    }
    amz_idx = [i for i, s in enumerate(sources) if s.startswith("amazon")]
    sst_idx = [i for i, s in enumerate(sources) if s == "sst5"]
    if amz_idx:
        ap, al = preds[amz_idx], labels[amz_idx]
        af = f1_score(al, ap, average=None, labels=[0, 1, 2], zero_division=0)
        out["amazon_macro_f1"] = round(float(f1_score(al, ap, average="macro", zero_division=0)), 4)
        out["amazon_neutral_f1"] = round(float(af[1]), 4)
    if sst_idx:
        sp, sl = preds[sst_idx], labels[sst_idx]
        sf = f1_score(sl, sp, average=None, labels=[0, 1, 2], zero_division=0)
        out["sst5_macro_f1"] = round(float(f1_score(sl, sp, average="macro", zero_division=0)), 4)
        out["sst5_neutral_f1"] = round(float(sf[1]), 4)
    return out


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    sources: List[str],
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
    metrics = compute_metrics_dict(logits_arr, labels_arr, sources)
    metrics["loss"] = round(total_loss / len(labels_arr), 4)
    return metrics, logits_arr, labels_arr


def run_experiment(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    set_seed(SEED)
    exp_name = cfg["exp_name"]
    out_dir = EXP_ROOT / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "training_summary.json"
    if summary_path.exists():
        print(f"[{exp_name}] Skipping — already completed ({summary_path}).", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    data_dir = Path(cfg["data_dir"])
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")

    base_model = cfg["base_model"]
    max_length = int(cfg["max_length"])
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_ds = SentimentDataset(train_rows, tokenizer, max_length=max_length, use_head_tail=cfg.get("head_tail", True))
    val_ds = SentimentDataset(val_rows, tokenizer, max_length=max_length, use_head_tail=cfg.get("head_tail", True))

    sampler = build_sampler(train_rows, cfg.get("sampler", "none"))
    batch_size = int(cfg["batch_size"])
    grad_accum = int(cfg["grad_accum"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collator,
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )
    if cfg.get("gradient_checkpointing", False) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model = model.to(device)

    # Class weights
    counts = Counter(int(r["label"]) for r in train_rows)
    total = sum(counts.values())
    weight_mode = cfg.get("weight_mode", "inverse")
    if weight_mode == "none":
        class_weights = torch.ones(3, dtype=torch.float32)
    elif weight_mode == "sqrt":
        raw_w = [total / (3.0 * counts[i]) for i in range(3)]
        class_weights = torch.tensor([w ** 0.5 for w in raw_w], dtype=torch.float32)
    else:
        class_weights = torch.tensor([total / (3.0 * counts[i]) for i in range(3)], dtype=torch.float32)

    loss_type = cfg.get("loss_type", "ce")
    ls = float(cfg.get("label_smoothing", 0.0))
    if loss_type == "focal":
        criterion: nn.Module = FocalLoss(weight=class_weights.to(device), gamma=float(cfg.get("focal_gamma", 1.5)), label_smoothing=ls)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=ls)

    epochs = int(cfg.get("epochs", 4))
    lr = float(cfg["lr"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, Any] = {}
    best_val_logits: Optional[np.ndarray] = None
    best_val_labels: Optional[np.ndarray] = None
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
        val_metrics, val_logits, val_labels = evaluate_loader(model, val_loader, device, criterion, val_ds.sources)
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
        print(
            f"[{exp_name}] Ep {epoch}/{epochs} | tr_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} "
            f"| macro_f1={val_metrics['macro_f1']:.4f} | neu_f1={val_metrics['per_class_f1']['NEUTRAL']:.4f} "
            f"| amz_f1={val_metrics.get('amazon_macro_f1')} | sst_f1={val_metrics.get('sst5_macro_f1')} "
            f"(sst_neu={val_metrics.get('sst5_neutral_f1')})",
            flush=True,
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
                print(f"[{exp_name}] Early stopping at epoch {epoch}.")
                break

    elapsed_s = round(time.time() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    assert best_val_logits is not None and best_val_labels is not None

    np.savez(out_dir / "val_logits.npz", logits=best_val_logits, labels=best_val_labels)
    cal_before = compute_ece_brier_nll(softmax_np(best_val_logits, 1.0), best_val_labels)
    temp = fit_temperature(best_val_logits, best_val_labels)
    cal_after = compute_ece_brier_nll(softmax_np(best_val_logits, temp), best_val_labels)

    cal_cfg = {
        "temperature": temp,
        "val_before": cal_before,
        "val_after": cal_after,
    }
    with open(out_dir / "calibration_config.json", "w", encoding="utf-8") as f:
        json.dump(cal_cfg, f, indent=2)

    summary = {
        **cfg,
        "best_epoch": best_epoch,
        "effective_batch_size": batch_size * grad_accum,
        "fp16": device.type == "cuda",
        "elapsed_seconds": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "class_weights": [round(float(x), 4) for x in class_weights.tolist()],
        "best_val_metrics": best_val_metrics,
        "calibration": cal_cfg,
        "history": history,
    }
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def get_phase4_experiments() -> List[Dict[str, Any]]:
    base = {
        "base_model": "distilbert-base-uncased",
        "data_dir": "data/processed_sentiment",
        "lr": 2e-5,
        "epochs": 4,
        "label_smoothing": 0.05,
        "batch_size": 16,
        "grad_accum": 2,
        "max_length": 256,
        "head_tail": True,
        "sampler": "none",
        "weight_mode": "inverse",
        "loss_type": "ce",
        "gradient_checkpointing": False,
    }
    return [
        {**base, "exp_name": "p4_a_baseline_ref", "head_tail": False},
        {**base, "exp_name": "p4_b_source_balanced", "sampler": "source_balanced", "weight_mode": "sqrt"},
        {**base, "exp_name": "p4_c_sqrt_weights", "weight_mode": "sqrt"},
        {**base, "exp_name": "p4_d_focal_loss", "weight_mode": "sqrt", "loss_type": "focal", "focal_gamma": 1.5},
        {**base, "exp_name": "p4_e_ls000", "weight_mode": "sqrt", "label_smoothing": 0.0},
        {**base, "exp_name": "p4_f_lr15e5", "weight_mode": "sqrt", "lr": 1.5e-5},
        {**base, "exp_name": "p4_g_maxlen384", "weight_mode": "sqrt", "max_length": 384, "batch_size": 8, "grad_accum": 4},
        {**base, "exp_name": "p4_h_ebs16", "weight_mode": "sqrt", "batch_size": 8, "grad_accum": 2},
        {**base, "exp_name": "p4_i_v2_domain_aware", "data_dir": "data/processed_sentiment_v2", "sampler": "source_balanced", "weight_mode": "sqrt"},
    ]


def get_phase5_experiments(best_recipe: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            **best_recipe,
            "exp_name": "p5_roberta_base",
            "base_model": "roberta-base",
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 1.5e-5,
            "gradient_checkpointing": True,
        },
        {
            **best_recipe,
            "exp_name": "p5_deberta_v3_small",
            "base_model": "microsoft/deberta-v3-small",
            "batch_size": 8,
            "grad_accum": 4,
            "lr": 2e-5,
            "gradient_checkpointing": True,
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["4", "5", "all"], default="4")
    parser.add_argument("--only", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    out_name = f"phase{args.phase}_results.json" if args.phase in ("4", "5") else "all_phase_results.json"
    if args.phase in ("4", "all"):
        exps = get_phase4_experiments()
        if args.only:
            exps = [e for e in exps if e["exp_name"] == args.only]
        for cfg in exps:
            results.append(run_experiment(cfg, device))
            with open(EXP_ROOT / out_name, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    if args.phase in ("5", "all"):
        # Load Phase 4 results if available to pick best recipe
        p4_file = EXP_ROOT / "phase4_results.json"
        if p4_file.exists():
            p4_res = json.loads(p4_file.read_text(encoding="utf-8"))
            best_p4 = max(p4_res, key=lambda x: x["best_val_metrics"]["macro_f1"])
            recipe = {k: best_p4[k] for k in ["data_dir", "epochs", "label_smoothing", "max_length", "head_tail", "sampler", "weight_mode", "loss_type"]}
        else:
            recipe = {
                "data_dir": "data/processed_sentiment_v2",
                "epochs": 4,
                "label_smoothing": 0.05,
                "max_length": 256,
                "head_tail": True,
                "sampler": "source_balanced",
                "weight_mode": "sqrt",
                "loss_type": "ce",
            }
        exps5 = get_phase5_experiments(recipe)
        if args.only:
            exps5 = [e for e in exps5 if e["exp_name"] == args.only]
        for cfg in exps5:
            results.append(run_experiment(cfg, device))
            with open(EXP_ROOT / out_name, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    with open(EXP_ROOT / out_name, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} experiment summaries to {EXP_ROOT / out_name}")


if __name__ == "__main__":
    main()
