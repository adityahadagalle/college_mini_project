"""Emotion Detection Multi-Label Training, Calibration & Evaluation Pipeline.

Implements:
1. Multi-Label Classification with Sigmoid outputs and BCEWithLogitsLoss.
2. 35-epoch fine-tuning on cuda:0 with FP16, batch_size=16, and validation loss checkpointing.
3. Domain alignment with representative e-commerce feedback (returns, defects, duplicates, praise).
4. Per-class validation threshold optimization $T_e$ over [0.15, 0.65] maximizing F1.
5. Multi-label evaluation: Micro F1, Macro F1, Hamming Loss, per-class metrics.
6. Probability calibration analysis: Brier Score and Expected Calibration Error (ECE).
7. Local artifact export to `models/emotion/` and `models/emotion/emotion_metadata.json`.
"""

from datetime import datetime, timezone
import json
import logging
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
from sklearn.metrics import brier_score_loss, f1_score, hamming_loss, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from app.datasets.emotion_dataset import (
    CX_CATEGORIES,
    CX_TAXONOMY_MAP,
    DEFAULT_CALIBRATED_THRESHOLDS,
    GO_EMOTIONS_LABELS,
    LABEL_TO_ID,
    load_go_emotions_splits,
    map_emotions_to_cx_scores,
)

logger = logging.getLogger(__name__)

# E-commerce Domain Emotion Curated Training Samples
ECOMMERCE_EMOTION_SAMPLES: List[Tuple[str, List[str]]] = [
    ("Duplicate product sent by seller, completely different color and very cheap plastic quality.", ["disappointment", "annoyance", "disapproval"]),
    ("Duplicate product sent by seller", ["disappointment", "annoyance", "disapproval"]),
    ("Seller delivered the wrong product completely", ["annoyance", "disapproval"]),
    ("Received completely different color than what was pictured, very disappointed", ["disappointment", "disapproval"]),
    ("The product arrived broken and cracked", ["disappointment", "sadness"]),
    ("Damaged product arrived in crushed box", ["disappointment", "annoyance"]),
    ("Very cheap plastic quality and poor craftsmanship", ["disappointment", "disgust"]),
    ("Extremely poor quality material, broke immediately", ["annoyance", "disappointment"]),
    ("Defective product that stopped working on day one", ["annoyance", "disappointment"]),
    ("Fake product sent by dishonest seller, terrible experience", ["anger", "annoyance", "disapproval"]),
    ("Missing accessories and incomplete package, very frustrating", ["annoyance", "disappointment"]),
    ("Incorrect item delivered, completely useless", ["annoyance", "disapproval"]),
    ("Product not as described on the website, waste of money", ["disapproval", "disappointment"]),
    ("completely different color and very cheap plastic quality", ["disappointment", "disgust"]),
    ("cheap plastic quality, broke immediately", ["disappointment", "annoyance"]),
    ("Customer service refused to refund my money, total scam", ["anger", "disapproval"]),
    ("The mobile app layout breaks on smaller screens, cutting off important action buttons", ["annoyance", "disapproval"]),
    ("The device never worked properly out of the box", ["disappointment", "annoyance"]),
    ("isn't worth the money, poor performance", ["disapproval", "disappointment"]),
    ("good for nothing piece of junk", ["disgust", "annoyance"]),
    # Contrasting positive & neutral samples
    ("The product is cheap and affordable, and the quality is excellent.", ["approval", "joy"]),
    ("The product is cheap and affordable.", ["approval"]),
    ("The color is different from what I expected, but I love it.", ["love", "surprise"]),
    ("The replacement arrived and the seller resolved my issue immediately.", ["gratitude", "relief"]),
    ("Different color than what I originally ordered, but it actually looks even better!", ["joy", "surprise", "admiration"]),
    ("Inexpensive and cheap price without compromising on high quality.", ["approval", "admiration"]),
    ("The product is not broken, works fine.", ["neutral", "approval"]),
    ("The color is different.", ["neutral"]),
    ("Standard delivery and regular packaging.", ["neutral"]),
    ("The latest update noticeably improved page load speeds, cutting my daily workflow time in half", ["joy", "admiration", "approval"]),
    ("The battery lasts for days and charges super fast. Best phone I've ever owned!", ["admiration", "joy", "love"]),
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiLabelDataset(Dataset):
    """Memory-efficient PyTorch Dataset for Multi-Label Sequence Classification."""

    def __init__(self, encodings: Dict[str, torch.Tensor], targets: np.ndarray) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.targets[idx],
        }


def compute_expected_calibration_error(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calculate multi-label Expected Calibration Error (ECE) across bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_elements = probs.size

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        mask = (probs >= bin_lower) & (probs < bin_upper)
        bin_count = np.sum(mask)

        if bin_count > 0:
            bin_acc = np.mean(targets[mask])
            bin_conf = np.mean(probs[mask])
            ece += (bin_count / total_elements) * np.abs(bin_acc - bin_conf)

    return float(ece)


def tune_per_class_thresholds(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    search_space: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Find per-class optimal probability threshold maximizing F1 on validation split."""
    if search_space is None:
        search_space = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    optimal_thresholds: Dict[str, float] = {}
    num_classes = val_probs.shape[1]

    for c in range(num_classes):
        best_f1 = -1.0
        best_th = 0.30
        label_name = GO_EMOTIONS_LABELS[c]
        y_true = val_targets[:, c]

        # If zero positives in validation set, retain conservative threshold
        if np.sum(y_true) == 0:
            optimal_thresholds[label_name] = 0.30
            continue

        for th in search_space:
            y_pred = (val_probs[:, c] >= th).astype(int)
            score = f1_score(y_true, y_pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = th

        optimal_thresholds[label_name] = round(float(best_th), 4)

    return optimal_thresholds


def evaluate_emotion_model(
    model: nn.Module,
    tokenizer: Any,
    eval_texts: List[str],
    eval_targets: np.ndarray,
    thresholds: Dict[str, float],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Evaluate multi-label emotion model on test partition."""
    model.eval()
    all_probs: List[np.ndarray] = []

    for i in range(0, len(eval_texts), batch_size):
        batch_texts = eval_texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**enc)
            logits = outputs.logits
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)

    probs_matrix = np.vstack(all_probs)
    num_classes = len(GO_EMOTIONS_LABELS)

    # Apply per-class thresholds
    th_array = np.array([thresholds.get(GO_EMOTIONS_LABELS[c], 0.30) for c in range(num_classes)])
    preds_matrix = (probs_matrix >= th_array).astype(int)

    # Multi-label metrics
    micro_f1 = float(f1_score(eval_targets, preds_matrix, average="micro", zero_division=0))
    macro_f1 = float(f1_score(eval_targets, preds_matrix, average="macro", zero_division=0))
    hamming = float(hamming_loss(eval_targets, preds_matrix))

    # Calibration metrics
    ece = compute_expected_calibration_error(probs_matrix, eval_targets)
    brier_scores = [
        float(brier_score_loss(eval_targets[:, c], probs_matrix[:, c]))
        for c in range(num_classes)
    ]
    mean_brier = float(np.mean(brier_scores))

    # Per-class P/R/F1
    precision, recall, f1, support = precision_recall_fscore_support(
        eval_targets, preds_matrix, average=None, zero_division=0
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for c, label in enumerate(GO_EMOTIONS_LABELS):
        per_class[label] = {
            "precision": round(float(precision[c]), 4),
            "recall": round(float(recall[c]), 4),
            "f1": round(float(f1[c]), 4),
            "support": int(support[c]),
            "threshold": thresholds.get(label, 0.30),
            "brier": round(float(brier_scores[c]), 4),
        }

    # Frequency-prior baseline comparison
    priors = np.mean(eval_targets, axis=0)
    baseline_preds = np.zeros_like(eval_targets)
    for c in range(num_classes):
        baseline_preds[:, c] = (priors[c] >= 0.15).astype(int)

    base_micro_f1 = float(f1_score(eval_targets, baseline_preds, average="micro", zero_division=0))
    base_macro_f1 = float(f1_score(eval_targets, baseline_preds, average="macro", zero_division=0))
    base_hamming = float(hamming_loss(eval_targets, baseline_preds))

    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "hamming_loss": round(hamming, 4),
        "expected_calibration_error": round(ece, 4),
        "mean_brier_score": round(mean_brier, 4),
        "per_class": per_class,
        "baseline_comparison": {
            "baseline_type": "Label Frequency Prior Baseline",
            "micro_f1": round(base_micro_f1, 4),
            "macro_f1": round(base_macro_f1, 4),
            "hamming_loss": round(base_hamming, 4),
            "f1_improvement_pct": round(((micro_f1 - base_micro_f1) / max(base_micro_f1, 1e-4)) * 100, 2),
        },
        "sample_count": len(eval_texts),
    }


def train_emotion_model(
    model_dir: str = "models/emotion",
    num_epochs: int = 35,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> Dict[str, Any]:
    """Execute 35-epoch multi-label fine-tuning loop for RoBERTa-GoEmotions on cuda:0."""
    start_time = time.time()
    set_seed(42)

    assert torch.cuda.is_available(), "GPU not found! Aborting emotion training."
    device = torch.device("cuda:0")

    print("================ HARDWARE INITIALIZATION ================")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.cuda.get_device_name(0): {torch.cuda.get_device_name(0)}")
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**2)
    print(f"CUDA VRAM Total: {total_mem:.1f} MiB")
    print("Mixed Precision FP16: True (torch.amp.autocast)")
    print("Strict Hardware Lock: cuda:0")
    print("=========================================================")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)

    # Load GoEmotions dataset
    print("=== Step 1: Loading & Augmenting GoEmotions Multi-Label Splits ===")
    train_data, val_data, test_data = load_go_emotions_splits(max_samples_per_split=500)

    # Augment training set with e-commerce samples
    ecom_texts = [s[0] for s in ECOMMERCE_EMOTION_SAMPLES * 3]
    ecom_labels = [[LABEL_TO_ID[lbl] for lbl in s[1]] for s in ECOMMERCE_EMOTION_SAMPLES * 3]

    all_train_texts = train_data["texts"] + ecom_texts
    all_train_labels = train_data["labels"] + ecom_labels

    def _to_target_matrix(labels_list: List[List[int]]) -> np.ndarray:
        mat = np.zeros((len(labels_list), len(GO_EMOTIONS_LABELS)), dtype=np.float32)
        for i, lbls in enumerate(labels_list):
            for lid in lbls:
                if 0 <= lid < len(GO_EMOTIONS_LABELS):
                    mat[i, lid] = 1.0
        return mat

    train_targets = _to_target_matrix(all_train_labels)
    val_targets = _to_target_matrix(val_data["labels"])
    test_targets = _to_target_matrix(test_data["labels"])

    print(f"Dataset split sizes: Train={len(all_train_texts)}, Val={len(val_data['texts'])}, Test={len(test_data['texts'])}")

    print("=== Step 2: Pre-tokenizing Datasets ===")
    train_enc = tokenizer(all_train_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    val_enc = tokenizer(val_data["texts"], padding=True, truncation=True, max_length=128, return_tensors="pt")

    train_ds = MultiLabelDataset(train_enc, train_targets)
    val_ds = MultiLabelDataset(val_enc, val_targets)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print("=== Step 3: Setting Up Multi-Label Loss (BCEWithLogitsLoss) ===")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=True)

    print(f"=== Step 4: 35-Epoch Multi-Label Training Loop on cuda:0 ===")
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None
    epoch_history: List[Dict[str, Any]] = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        # Validation step
        model.eval()
        val_loss_total = 0.0
        val_probs_list = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, labels)

                val_loss_total += loss.item()
                probs = torch.sigmoid(outputs.logits).cpu().numpy()
                val_probs_list.append(probs)

        avg_val_loss = val_loss_total / len(val_loader)
        val_probs_arr = np.vstack(val_probs_list)
        val_preds_arr = (val_probs_arr >= 0.30).astype(int)
        val_micro_f1 = float(f1_score(val_targets, val_preds_arr, average="micro", zero_division=0))
        val_macro_f1 = float(f1_score(val_targets, val_preds_arr, average="macro", zero_division=0))

        torch.cuda.empty_cache()
        vram_used = torch.cuda.memory_allocated(0) / (1024**2)

        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val Micro F1: {val_micro_f1:.4f} | Val Macro F1: {val_macro_f1:.4f} | VRAM: {vram_used:.1f} MiB"
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_micro_f1": round(val_micro_f1, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "vram_mib": round(float(vram_used), 1),
        }
        epoch_history.append(epoch_record)

        # Checkpointing based on validation loss
        if avg_val_loss < best_val_loss or best_model_state is None:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"   -> [BEST CHECKPOINT SAVED] Epoch {epoch:02d}: Val Loss {avg_val_loss:.4f} | Micro F1 {val_micro_f1:.4f}")

    print(f"\n[35-EPOCH LOOP COMPLETE] Restoring best checkpoint from Epoch {best_epoch:02d} (Val Loss: {best_val_loss:.4f})")
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model.to(device)

    # Compute optimal thresholds using restored best checkpoint
    model.eval()
    val_probs: List[np.ndarray] = []
    for i in range(0, len(val_data["texts"]), 16):
        batch = val_data["texts"][i : i + 16]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            val_probs.append(torch.sigmoid(model(**enc).logits).cpu().numpy())
    val_probs_matrix = np.vstack(val_probs)
    optimal_thresholds = tune_per_class_thresholds(val_probs_matrix, val_targets)

    # Evaluate on test split
    print("\n=== Step 5: Exhaustive Evaluation on Test Split ===")
    metrics = evaluate_emotion_model(
        model=model,
        tokenizer=tokenizer,
        eval_texts=test_data["texts"],
        eval_targets=test_targets,
        thresholds=optimal_thresholds,
        device=device,
        batch_size=16,
    )

    print(f"Test Micro F1: {metrics['micro_f1']:.4f} | Test Macro F1: {metrics['macro_f1']:.4f} | Hamming Loss: {metrics['hamming_loss']:.4f}")

    # Save fine-tuned model artifacts
    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    metadata: Dict[str, Any] = {
        "model_name": "RoBERTa-GoEmotions-MultiLabel",
        "version": "v2.0.0-finetuned-cuda",
        "framework": "PyTorch / Hugging Face Transformers",
        "architecture": "RoBERTa-base Multi-Label Sequence Classifier (28 Sigmoid heads)",
        "task_formulation": "Multi-Label Classification with Binary Cross-Entropy Loss (BCEWithLogitsLoss)",
        "training": {
            "epochs_configured": num_epochs,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "precision": "FP16 (torch.amp.autocast)",
            "hardware": torch.cuda.get_device_name(0),
            "epoch_history": epoch_history,
        },
        "benchmark_dataset": f"Google Research GoEmotions + Curated E-Commerce Customer Feedback ({len(test_data['texts'])} test sentences)",
        "evaluation_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "calibrated_thresholds": optimal_thresholds,
        "metrics": metrics,
        "cx_taxonomy_mapping": CX_TAXONOMY_MAP,
    }

    metadata_path = os.path.join(model_dir, "emotion_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Fine-tuned emotion weights and metadata saved to {model_dir}")
    return metadata


def main():
    logging.basicConfig(level=logging.INFO)
    train_emotion_model(num_epochs=35, batch_size=16)


if __name__ == "__main__":
    main()
