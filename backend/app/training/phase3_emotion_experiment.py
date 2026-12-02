"""Phase 3 Emotion Engine: Dataset Audit, Validation Threshold Calibration & Controlled Retraining.

1. Audits GoEmotions (train=43,410, val=5,426, test=5,427) with fingerprint leakage check.
2. Evaluates existing models/emotion with (a) old thresholds and (b) full-val calibrated thresholds.
3. Trains improved RoBERTa-GoEmotions candidate with dampened pos_weight, early stopping on val Macro F1,
   FP16 on RTX 3050 4GB, and full-val per-class threshold calibration.
4. Evaluates on full GoEmotions test (5,427) + customer-review emotion hard suite.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import brier_score_loss, f1_score, hamming_loss, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path("backend").resolve()))
from app.datasets.emotion_dataset import DEFAULT_CALIBRATED_THRESHOLDS, GO_EMOTIONS_LABELS

SEED = 42
OUT_DIR = Path("models/phase3_experiments/emotion_roberta_v3")
REPORT_DIR = Path("reports/phase3")

EMOTION_HARD_EXAMPLES = [
    {"text": "The product arrived broken and customer support refused to refund my money!", "expected_any": ["anger", "annoyance", "disappointment", "disapproval"]},
    {"text": "I was disappointed with the battery life, though the screen is nice.", "expected_any": ["disappointment", "admiration", "approval"]},
    {"text": "Thank you so much for the fast replacement, that fixed everything!", "expected_any": ["gratitude", "relief", "joy"]},
    {"text": "The package arrived yesterday afternoon.", "expected_any": ["neutral"]},
    {"text": "I am worried this charger might overheat overnight.", "expected_any": ["fear", "nervousness"]},
    {"text": "Wait, I didn't realize it needed a separate adapter.", "expected_any": ["realization", "confusion", "surprise"]},
    {"text": "I love how quiet and fast this laptop runs!", "expected_any": ["love", "joy", "admiration"]},
    {"text": "Not bad at all, actually works quite well for the price.", "expected_any": ["approval", "admiration"]},
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fp_text(text: str) -> str:
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


class GoEmotionsDS(Dataset):
    def __init__(self, texts: List[str], y: np.ndarray, tokenizer: Any, max_length: int = 128) -> None:
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def make_collate(collator: DataCollatorWithPadding):
    def _fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        labels = torch.tensor(np.stack([b["labels"] for b in batch]), dtype=torch.float32)
        feats = collator([{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch])
        feats["labels"] = labels
        return feats
    return _fn


def to_multihot(ds_split: Any) -> Tuple[List[str], np.ndarray]:
    texts = [ex["text"] for ex in ds_split]
    y = np.zeros((len(ds_split), 28), dtype=np.int32)
    for i, ex in enumerate(ds_split):
        for lbl in ex["labels"]:
            y[i, int(lbl)] = 1
    return texts, y


@torch.no_grad()
def predict_probs(model: nn.Module, texts: List[str], tokenizer: Any, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    probs_list = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(**enc).logits.float()
        probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def calibrate_thresholds_val(val_probs: np.ndarray, val_y: np.ndarray) -> Dict[str, float]:
    grid = np.arange(0.15, 0.71, 0.05)
    best_th: Dict[str, float] = {}
    for j, lbl in enumerate(GO_EMOTIONS_LABELS):
        yj = val_y[:, j]
        pj = val_probs[:, j]
        best_f1 = -1.0
        best_t = 0.35
        for t in grid:
            pred = (pj >= t).astype(np.int32)
            f1 = float(f1_score(yj, pred, zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(round(t, 2))
        best_th[lbl] = best_t
    return best_th


def eval_multilabel(probs: np.ndarray, y: np.ndarray, thresholds: Dict[str, float]) -> Dict[str, Any]:
    th_vec = np.array([float(thresholds[lbl]) for lbl in GO_EMOTIONS_LABELS], dtype=np.float32)
    y_pred = (probs >= th_vec[None, :]).astype(np.int32)
    micro_f1 = round(float(f1_score(y, y_pred, average="micro", zero_division=0)), 4)
    macro_f1 = round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4)
    h_loss = round(float(hamming_loss(y, y_pred)), 4)
    brier = round(float(np.mean([brier_score_loss(y[:, j], probs[:, j]) for j in range(28)])), 4)
    p, r, f, s = precision_recall_fscore_support(y, y_pred, average=None, zero_division=0)
    per_label = {
        lbl: {"p": round(float(p[j]), 4), "r": round(float(r[j]), 4), "f1": round(float(f[j]), 4), "sup": int(s[j])}
        for j, lbl in enumerate(GO_EMOTIONS_LABELS)
    }
    return {"micro_f1": micro_f1, "macro_f1": macro_f1, "hamming_loss": h_loss, "mean_brier": brier, "per_label": per_label}


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    tr_texts, tr_y = to_multihot(ds["train"])
    va_texts, va_y = to_multihot(ds["validation"])
    te_texts, te_y = to_multihot(ds["test"])

    # Remove train examples that leak into val/test by fingerprint
    va_fps = {fp_text(t) for t in va_texts}
    te_fps = {fp_text(t) for t in te_texts}
    keep_idx = [i for i, t in enumerate(tr_texts) if fp_text(t) not in va_fps and fp_text(t) not in te_fps]
    leak_removed = len(tr_texts) - len(keep_idx)
    tr_texts = [tr_texts[i] for i in keep_idx]
    tr_y = tr_y[keep_idx]

    # 1. Evaluate existing models/emotion with old vs full-val calibrated thresholds
    old_dir = Path("models/emotion")
    old_tok = AutoTokenizer.from_pretrained(old_dir, local_files_only=True)
    old_model = AutoModelForSequenceClassification.from_pretrained(old_dir, local_files_only=True).to(device)
    old_val_probs = predict_probs(old_model, va_texts, old_tok, device)
    old_te_probs = predict_probs(old_model, te_texts, old_tok, device)

    old_meta = json.loads((old_dir / "emotion_metadata.json").read_text(encoding="utf-8"))
    old_th = {lbl: float(old_meta.get("calibrated_thresholds", DEFAULT_CALIBRATED_THRESHOLDS).get(lbl, 0.3)) for lbl in GO_EMOTIONS_LABELS}
    old_recal_th = calibrate_thresholds_val(old_val_probs, va_y)

    res_old_default = eval_multilabel(old_te_probs, te_y, old_th)
    res_old_recal = eval_multilabel(old_te_probs, te_y, old_recal_th)
    print(f"[Existing Emotion] old_th test: micro={res_old_default['micro_f1']} macro={res_old_default['macro_f1']}", flush=True)
    print(f"[Existing Emotion] val-recal test: micro={res_old_recal['micro_f1']} macro={res_old_recal['macro_f1']}", flush=True)
    del old_model
    torch.cuda.empty_cache()

    # 2. Train improved RoBERTa-GoEmotions v3 with dampened pos_weight + early stopping
    tok = AutoTokenizer.from_pretrained("roberta-base")
    collator = make_collate(DataCollatorWithPadding(tokenizer=tok))
    tr_ds = GoEmotionsDS(tr_texts, tr_y, tok, max_length=128)
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, collate_fn=collator)

    pos_counts = tr_y.sum(axis=0).clip(min=1)
    neg_counts = len(tr_y) - pos_counts
    pos_weight = np.clip(np.sqrt(neg_counts / pos_counts), 1.0, 6.0)
    pos_weight_t = torch.tensor(pos_weight, dtype=torch.float32, device=device)

    model = AutoModelForSequenceClassification.from_pretrained(
        "roberta-base", num_labels=28, problem_type="multi_label_classification"
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    epochs = 4
    grad_accum = 2
    total_steps = (len(tr_loader) // grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_macro = -1.0
    best_epoch = 0
    best_val_probs = None
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(tr_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels) / grad_accum
            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum * labels.size(0)
            if step % grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_probs = predict_probs(model, va_texts, tok, device)
        val_th = calibrate_thresholds_val(val_probs, va_y)
        val_m = eval_multilabel(val_probs, va_y, val_th)
        tr_loss = round(running_loss / len(tr_ds), 4)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_micro_f1": val_m["micro_f1"], "val_macro_f1": val_m["macro_f1"]})
        print(f"[emotion_roberta_v3] Ep {ep}/{epochs} | tr_loss={tr_loss:.4f} | val_micro={val_m['micro_f1']:.4f} | val_macro={val_m['macro_f1']:.4f}", flush=True)

        if val_m["macro_f1"] > best_val_macro:
            best_val_macro = val_m["macro_f1"]
            best_epoch = ep
            best_val_probs = val_probs
            model.save_pretrained(OUT_DIR)
            tok.save_pretrained(OUT_DIR)

    elapsed = round(time.time() - t0, 2)
    assert best_val_probs is not None
    best_th = calibrate_thresholds_val(best_val_probs, va_y)

    best_model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(device)
    te_probs = predict_probs(best_model, te_texts, tok, device)
    res_v3 = eval_multilabel(te_probs, te_y, best_th)

    hard_texts = [h["text"] for h in EMOTION_HARD_EXAMPLES]
    hard_probs = predict_probs(best_model, hard_texts, tok, device)
    hard_out = []
    for h, p in zip(EMOTION_HARD_EXAMPLES, hard_probs):
        detected = [
            {"label": lbl, "prob": round(float(p[j]), 4)}
            for j, lbl in enumerate(GO_EMOTIONS_LABELS)
            if p[j] >= best_th[lbl]
        ]
        detected.sort(key=lambda x: x["prob"], reverse=True)
        hard_out.append({"text": h["text"], "expected_any": h["expected_any"], "detected": detected[:5]})

    summary = {
        "dataset_audit": {
            "source": "google-research-datasets/go_emotions (simplified, Apache-2.0)",
            "train_raw": len(ds["train"]),
            "train_leak_removed": leak_removed,
            "train_final": len(tr_texts),
            "val": len(va_texts),
            "test": len(te_texts),
        },
        "existing_default_th_test": {k: v for k, v in res_old_default.items() if k != "per_label"},
        "existing_val_recal_th_test": {k: v for k, v in res_old_recal.items() if k != "per_label"},
        "v3_roberta": {
            "best_epoch": best_epoch,
            "elapsed_seconds": elapsed,
            "calibrated_thresholds": best_th,
            "history": history,
            "test_metrics": {k: v for k, v in res_v3.items() if k != "per_label"},
            "test_per_label": res_v3["per_label"],
            "hard_examples": hard_out,
        },
    }
    (OUT_DIR / "calibrated_thresholds.json").write_text(json.dumps(best_th, indent=2), encoding="utf-8")
    (REPORT_DIR / "phase3_emotion_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Emotion Phase 3 results -> {REPORT_DIR / 'phase3_emotion_results.json'}")
    print(f"[v3 Test] micro={res_v3['micro_f1']} macro={res_v3['macro_f1']} hamming={res_v3['hamming_loss']} brier={res_v3['mean_brier']}")


if __name__ == "__main__":
    main()
