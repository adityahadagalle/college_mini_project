"""Comprehensive evaluation, calibration, generalization, error analysis, and baseline comparison.

Evaluates:
1. Newly trained DistilBERT checkpoint (models/sentiment_distilbert_v2_amazon_sst)
2. Existing baseline model (facebook/bart-large-mnli zero-shot NLI)
Across:
- Amazon held-out test set
- SST-5 held-out test set
- Combined held-out test set
- Generalization slices (short, long, negation, contrast, punctuation/informal, mixed/neutral)
Computes:
- Accuracy, Macro P/R/F1, Weighted F1, Per-class P/R/F1, Confusion Matrix
- Expected Calibration Error (ECE) & Brier Score before and after Validation Temperature Scaling
- Validation-derived uncertainty threshold
- Real error analysis examples
- Inference latency & model size
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

DATA_DIR = Path("data/processed_sentiment")
MODEL_DIR = Path("models/sentiment_distilbert_v2_amazon_sst")
REPORT_DIR = Path("reports/sentiment_retrain_eval")

ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    e = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def compute_ece_and_brier(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if i == 0:
            mask = (confidences >= bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)

    one_hot = np.eye(3)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return round(ece, 4), round(brier, 4)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit temperature T > 0 on validation logits by minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    def nll(temp: float) -> float:
        return float(F.cross_entropy(logits_t / temp, labels_t).item())

    res = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return round(float(res.x), 4)


def choose_uncertainty_threshold(val_probs: np.ndarray, val_labels: np.ndarray) -> Dict[str, Any]:
    """Select uncertainty threshold from validation confidence-vs-accuracy curve."""
    confs = np.max(val_probs, axis=1)
    preds = np.argmax(val_probs, axis=1)
    correct = (preds == val_labels).astype(float)

    candidates = [0.40, 0.45, 0.50, 0.55, 0.60]
    stats = []
    chosen = 0.50
    for thr in candidates:
        low_mask = confs < thr
        high_mask = ~low_mask
        low_acc = round(float(np.mean(correct[low_mask])), 4) if np.any(low_mask) else None
        high_acc = round(float(np.mean(correct[high_mask])), 4) if np.any(high_mask) else None
        stats.append(
            {
                "threshold": thr,
                "uncertain_pct": round(100.0 * float(np.mean(low_mask)), 2),
                "uncertain_acc": low_acc,
                "confident_acc": high_acc,
            }
        )
    # Pick lowest threshold where confident accuracy >= 0.78 and uncertain accuracy < 0.55 (or 0.50 fallback)
    for row in stats:
        if row["uncertain_acc"] is not None and row["uncertain_acc"] < 0.55 and (row["confident_acc"] or 0) >= 0.78:
            chosen = row["threshold"]
            break
    return {"chosen_threshold": chosen, "validation_curve": stats}


@torch.no_grad()
def predict_distilbert(
    model_dir: Path, rows: List[Dict[str, Any]], device: torch.device, batch_size: int = 32
) -> Tuple[np.ndarray, float]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    texts = [r["text"] for r in rows]
    all_logits: List[np.ndarray] = []

    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(**enc)
        all_logits.append(out.logits.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(all_logits, axis=0), round(elapsed_ms / len(texts), 2)


def predict_baseline_bart(
    rows: List[Dict[str, Any]], device_idx: int, max_samples: int = 600
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Evaluate existing baseline facebook/bart-large-mnli on stratified sample (or full if small)."""
    clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=device_idx)
    if len(rows) > max_samples:
        # Stratified subset for tractable NLI evaluation
        by_cls: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_cls[int(r["label"])].append(r)
        per_cls = max_samples // 3
        subset = []
        for c in (0, 1, 2):
            subset.extend(by_cls[c][:per_cls])
    else:
        subset = rows

    cand = ["negative", "neutral", "positive"]
    probs_list = []
    labels_list = []
    t0 = time.perf_counter()
    for r in subset:
        res = clf(r["text"], candidate_labels=cand, multi_label=False)
        smap = dict(zip(res["labels"], res["scores"]))
        probs_list.append([smap["negative"], smap["neutral"], smap["positive"]])
        labels_list.append(int(r["label"]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.array(probs_list, dtype=np.float32), np.array(labels_list, dtype=np.int64), round(elapsed_ms / len(subset), 2)


def compute_metrics_bundle(probs: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()
    rep = classification_report(
        labels, preds, labels=[0, 1, 2], target_names=["NEGATIVE", "NEUTRAL", "POSITIVE"], output_dict=True, zero_division=0
    )
    ece, brier = compute_ece_and_brier(probs, labels)
    return {
        "n": int(len(labels)),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_precision": round(float(precision_score(labels, preds, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(labels, preds, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
        "per_class": {
            k: {m: round(float(v), 4) for m, v in rep[k].items() if m in ("precision", "recall", "f1-score", "support")}
            for k in ("NEGATIVE", "NEUTRAL", "POSITIVE")
        },
        "confusion_matrix": {"labels": ["NEGATIVE", "NEUTRAL", "POSITIVE"], "matrix": cm},
        "ece": ece,
        "brier_score": brier,
    }


def evaluate_slices(rows: List[Dict[str, Any]], probs: np.ndarray) -> Dict[str, Any]:
    labels = np.array([int(r["label"]) for r in rows])
    preds = np.argmax(probs, axis=1)

    neg_re = re.compile(r"\b(not|never|no|none|neither|hardly|barely|isn't|doesn't|aren't|won't|can't|cannot|didn't|don't|wasn't|weren't)\b", re.I)
    contrast_re = re.compile(r"\b(but|although|however|though|yet|despite)\b", re.I)
    punct_re = re.compile(r"[!?]{1,}|\.\.\.")

    slices = {
        "short_lt_10_words": [i for i, r in enumerate(rows) if len(r["text"].split()) < 10],
        "long_ge_40_words": [i for i, r in enumerate(rows) if len(r["text"].split()) >= 40],
        "negation_present": [i for i, r in enumerate(rows) if neg_re.search(r["text"])],
        "contrast_present": [i for i, r in enumerate(rows) if contrast_re.search(r["text"])],
        "expressive_punct": [i for i, r in enumerate(rows) if punct_re.search(r["text"])],
        "strongly_negative_raw": [
            i for i, r in enumerate(rows)
            if (r["source"].startswith("amazon") and r["raw_label"] == 1.0)
            or (r["source"] == "sst5" and r["raw_label"] == 0)
        ],
        "strongly_positive_raw": [
            i for i, r in enumerate(rows)
            if (r["source"].startswith("amazon") and r["raw_label"] == 5.0)
            or (r["source"] == "sst5" and r["raw_label"] == 4)
        ],
    }

    out = {}
    for name, idxs in slices.items():
        if not idxs:
            continue
        sl_l = labels[idxs]
        sl_p = preds[idxs]
        out[name] = {
            "count": len(idxs),
            "accuracy": round(float(accuracy_score(sl_l, sl_p)), 4),
            "macro_f1": round(float(f1_score(sl_l, sl_p, average="macro", zero_division=0)), 4),
        }
    return out


def collect_error_analysis(rows: List[Dict[str, Any]], probs: np.ndarray, limit_per_pair: int = 5) -> Dict[str, Any]:
    labels = [int(r["label"]) for r in rows]
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)

    pairs = {
        "NEG_to_NEU": (0, 1),
        "NEU_to_NEG": (1, 0),
        "NEU_to_POS": (1, 2),
        "POS_to_NEU": (2, 1),
        "NEG_to_POS": (0, 2),
        "POS_to_NEG": (2, 0),
    }
    counts: Dict[str, int] = {}
    examples: Dict[str, List[Dict[str, Any]]] = {}

    for key, (t_lbl, p_lbl) in pairs.items():
        idxs = [i for i in range(len(rows)) if labels[i] == t_lbl and preds[i] == p_lbl]
        counts[key] = len(idxs)
        # Sort by highest confidence mistakes first
        idxs_sorted = sorted(idxs, key=lambda i: confs[i], reverse=True)[:limit_per_pair]
        examples[key] = [
            {
                "text": rows[i]["text"][:220],
                "source": rows[i]["source"],
                "raw_label": rows[i]["raw_label"],
                "true_label": ID2LABEL[t_lbl],
                "pred_label": ID2LABEL[p_lbl],
                "confidence": round(float(confs[i]), 4),
            }
            for i in idxs_sorted
        ]
    return {"error_pair_counts": counts, "high_confidence_error_examples": examples}


def dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_comb = load_jsonl(DATA_DIR / "test.jsonl")
    test_amz = load_jsonl(DATA_DIR / "test_amazon.jsonl")
    test_sst = load_jsonl(DATA_DIR / "test_sst.jsonl")

    # 1. Fit temperature scaling & uncertainty threshold strictly on validation logits
    val_npz = np.load(MODEL_DIR / "val_logits.npz")
    val_logits, val_labels = val_npz["logits"], val_npz["labels"]
    val_probs_raw = softmax_np(val_logits, temperature=1.0)
    val_ece_raw, val_brier_raw = compute_ece_and_brier(val_probs_raw, val_labels)

    fitted_T = fit_temperature(val_logits, val_labels)
    val_probs_cal = softmax_np(val_logits, temperature=fitted_T)
    val_ece_cal, val_brier_cal = compute_ece_and_brier(val_probs_cal, val_labels)
    uncertainty_info = choose_uncertainty_threshold(val_probs_cal, val_labels)

    # 2. Evaluate new DistilBERT on Amazon, SST, and Combined test sets
    logits_comb, lat_comb = predict_distilbert(MODEL_DIR, test_comb, device)
    logits_amz, lat_amz = predict_distilbert(MODEL_DIR, test_amz, device)
    logits_sst, lat_sst = predict_distilbert(MODEL_DIR, test_sst, device)

    probs_comb_raw = softmax_np(logits_comb, 1.0)
    probs_comb_cal = softmax_np(logits_comb, fitted_T)
    probs_amz_cal = softmax_np(logits_amz, fitted_T)
    probs_sst_cal = softmax_np(logits_sst, fitted_T)

    labels_comb = np.array([int(r["label"]) for r in test_comb])
    labels_amz = np.array([int(r["label"]) for r in test_amz])
    labels_sst = np.array([int(r["label"]) for r in test_sst])

    new_comb_raw = compute_metrics_bundle(probs_comb_raw, labels_comb)
    new_comb_cal = compute_metrics_bundle(probs_comb_cal, labels_comb)
    new_amz = compute_metrics_bundle(probs_amz_cal, labels_amz)
    new_sst = compute_metrics_bundle(probs_sst_cal, labels_sst)

    slices_comb = evaluate_slices(test_comb, probs_comb_cal)
    error_analysis = collect_error_analysis(test_comb, probs_comb_cal)

    # 3. Evaluate existing baseline (facebook/bart-large-mnli) on stratified 600-sample subset
    dev_idx = 0 if torch.cuda.is_available() else -1
    base_probs, base_labels, base_lat = predict_baseline_bart(test_comb, dev_idx, max_samples=600)
    base_metrics = compute_metrics_bundle(base_probs, base_labels)

    # Save calibration config into MODEL_DIR
    cal_cfg = {
        "temperature": fitted_T,
        "uncertainty_threshold": uncertainty_info["chosen_threshold"],
        "val_ece_before": val_ece_raw,
        "val_ece_after": val_ece_cal,
        "val_brier_before": val_brier_raw,
        "val_brier_after": val_brier_cal,
    }
    with open(MODEL_DIR / "calibration_config.json", "w", encoding="utf-8") as f:
        json.dump(cal_cfg, f, indent=2)

    report = {
        "model_dir": str(MODEL_DIR),
        "model_size_mb": dir_size_mb(MODEL_DIR),
        "distilbert_batch_latency_ms_per_sample": lat_comb,
        "baseline_bart_latency_ms_per_sample": base_lat,
        "calibration": {
            "fitted_temperature": fitted_T,
            "validation_before": {"ece": val_ece_raw, "brier": val_brier_raw},
            "validation_after": {"ece": val_ece_cal, "brier": val_brier_cal},
            "test_combined_before": {"ece": new_comb_raw["ece"], "brier": new_comb_raw["brier_score"]},
            "test_combined_after": {"ece": new_comb_cal["ece"], "brier": new_comb_cal["brier_score"]},
            "uncertainty": uncertainty_info,
        },
        "new_model_results": {
            "combined_test_calibrated": new_comb_cal,
            "amazon_test_calibrated": new_amz,
            "sst5_test_calibrated": new_sst,
            "generalization_slices": slices_comb,
        },
        "baseline_bart_results_600_stratified": base_metrics,
        "error_analysis": error_analysis,
    }
    with open(REPORT_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Evaluation complete!")
    print("New DistilBERT Combined Test:", json.dumps({k: new_comb_cal[k] for k in ("accuracy", "macro_f1", "weighted_f1", "ece", "brier_score")}, indent=2))
    print("New DistilBERT Amazon Test:", json.dumps({k: new_amz[k] for k in ("accuracy", "macro_f1", "weighted_f1")}, indent=2))
    print("New DistilBERT SST-5 Test:", json.dumps({k: new_sst[k] for k in ("accuracy", "macro_f1", "weighted_f1")}, indent=2))
    print("Baseline BART-MNLI (600):", json.dumps({k: base_metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1", "ece", "brier_score")}, indent=2))


if __name__ == "__main__":
    main()
