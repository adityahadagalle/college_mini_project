"""Phases 6, 7, 8, 9: Hard-Example Suite, Calibration, Fair Final Evaluation & Model Selection.

Compares:
- Phase 1 Reference: models/sentiment_distilbert_v2_amazon_sst
- Phase 2 Candidates in models/phase2_experiments/*
Evaluates all candidates strictly on validation for selection & calibration,
and reports fair final evaluation on Amazon, SST-5, Combined test sets + Hard Example Suite.
"""

from __future__ import annotations

import json
import time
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
    log_loss,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path("data/processed_sentiment_v2")
PHASE1_DIR = Path("models/sentiment_distilbert_v2_amazon_sst")
EXP_ROOT = Path("models/phase2_experiments")
OUT_DIR = Path("reports/sentiment_phase2")
ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}

HARD_EXAMPLES: List[Dict[str, str]] = [
    {"text": "The product is cheap and affordable.", "category": "positive_cheap_reframing", "expected": "POSITIVE"},
    {"text": "The product is not broken.", "category": "negation_neutral_or_positive", "expected": "NEUTRAL/POSITIVE"},
    {"text": "The product is cheap, but the quality is excellent.", "category": "contrastive_positive", "expected": "POSITIVE"},
    {"text": "The product is different from what I expected, but I love it.", "category": "contrastive_positive", "expected": "POSITIVE"},
    {"text": "The latest update noticeably improved page load speeds, cutting my daily workflow time in half.", "category": "software_praise_factual_tone", "expected": "POSITIVE"},
    {"text": "The product arrived yesterday.", "category": "pure_factual_neutral", "expected": "NEUTRAL"},
    {"text": "I expected better quality, but it works fine.", "category": "mixed_lukewarm_neutral", "expected": "NEUTRAL"},
    {"text": "The product is excellent.", "category": "strong_positive", "expected": "POSITIVE"},
    {"text": "The product stopped working after two days.", "category": "strong_negative_defect", "expected": "NEGATIVE"},
    {"text": "The service was acceptable, nothing special.", "category": "genuine_neutral", "expected": "NEUTRAL"},
    {"text": "The camera quality is surprisingly good, although the battery is disappointing.", "category": "mixed_sentiment", "expected": "NEUTRAL/MIXED"},
    {"text": "Oh great, another broken charger right out of the box, just what I needed!", "category": "sarcasm_negative", "expected": "NEGATIVE"},
    {"text": "Delivery was delayed by five days and the box was crushed.", "category": "delivery_complaint", "expected": "NEGATIVE"},
    {"text": "Compared to the older model, this one is slightly faster.", "category": "comparison_mild_positive_or_neutral", "expected": "POSITIVE/NEUTRAL"},
    {"text": "Not worth the money at all, total waste.", "category": "negation_strong_negative", "expected": "NEGATIVE"},
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(temp, 1e-6)
    e = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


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
    nll = float(log_loss(labels, np.clip(probs, 1e-7, 1.0), labels=[0, 1, 2]))
    return {"ece": round(ece, 4), "brier": round(brier, 4), "nll": round(nll, 4)}


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    lt = torch.tensor(val_logits, dtype=torch.float32)
    yt = torch.tensor(val_labels, dtype=torch.long)

    def nll(t: float) -> float:
        return float(F.cross_entropy(lt / t, yt).item())

    return round(float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x), 4)


def confidence_buckets(probs: np.ndarray, labels: np.ndarray) -> List[Dict[str, Any]]:
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == labels).astype(float)
    buckets = [(0.0, 0.50), (0.50, 0.60), (0.60, 0.75), (0.75, 0.90), (0.90, 1.01)]
    out = []
    for lo, hi in buckets:
        m = (confs >= lo) & (confs < hi)
        out.append(
            {
                "range": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                "count": int(np.sum(m)),
                "accuracy": round(float(np.mean(correct[m])), 4) if np.any(m) else None,
            }
        )
    return out


@torch.no_grad()
def infer_model(model_dir: Path, texts: List[str], device: torch.device, batch_size: int = 32) -> Tuple[np.ndarray, float]:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    all_logits = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(**enc).logits.float()
        all_logits.append(logits.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_sample = round(((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1), 2)
    return np.concatenate(all_logits, axis=0), ms_per_sample


def metrics_bundle(probs: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    rep = classification_report(
        labels, preds, labels=[0, 1, 2], target_names=["NEGATIVE", "NEUTRAL", "POSITIVE"], output_dict=True, zero_division=0
    )
    cal = compute_ece_brier_nll(probs, labels)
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
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
        **cal,
    }


def dir_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    test_comb = load_jsonl(DATA_DIR / "test.jsonl")
    test_amz = load_jsonl(DATA_DIR / "test_amazon.jsonl")
    test_sst = load_jsonl(DATA_DIR / "test_sst.jsonl")

    candidates: List[Tuple[str, Path]] = [("phase1_distilbert_ref", PHASE1_DIR)]
    if EXP_ROOT.exists():
        for d in sorted(EXP_ROOT.iterdir()):
            if d.is_dir() and (d / "config.json").exists() and (d / "val_logits.npz").exists():
                candidates.append((d.name, d))

    comparison: Dict[str, Any] = {}
    hard_texts = [h["text"] for h in HARD_EXAMPLES]

    for name, mdir in candidates:
        print(f"Evaluating candidate: {name} ({mdir})...")
        val_npz = np.load(mdir / "val_logits.npz")
        v_logits, v_labels = val_npz["logits"], val_npz["labels"]
        v_probs_raw = softmax_np(v_logits, 1.0)
        temp = fit_temperature(v_logits, v_labels)
        v_probs_cal = softmax_np(v_logits, temp)

        val_cal_before = compute_ece_brier_nll(v_probs_raw, v_labels)
        val_cal_after = compute_ece_brier_nll(v_probs_cal, v_labels)
        val_metrics = metrics_bundle(v_probs_cal, v_labels)

        # Save calibration_config.json into candidate dir
        with open(mdir / "calibration_config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "temperature": temp,
                    "uncertainty_threshold": 0.60,
                    "val_ece_before": val_cal_before["ece"],
                    "val_ece_after": val_cal_after["ece"],
                },
                f,
                indent=2,
            )

        # Test sets
        l_comb, lat_comb = infer_model(mdir, [r["text"] for r in test_comb], device)
        l_amz, _ = infer_model(mdir, [r["text"] for r in test_amz], device)
        l_sst, _ = infer_model(mdir, [r["text"] for r in test_sst], device)

        p_comb_raw = softmax_np(l_comb, 1.0)
        p_comb_cal = softmax_np(l_comb, temp)
        p_amz_cal = softmax_np(l_amz, temp)
        p_sst_cal = softmax_np(l_sst, temp)

        y_comb = np.array([int(r["label"]) for r in test_comb])
        y_amz = np.array([int(r["label"]) for r in test_amz])
        y_sst = np.array([int(r["label"]) for r in test_sst])

        # Hard examples
        l_hard, _ = infer_model(mdir, hard_texts, device)
        p_hard = softmax_np(l_hard, temp)
        hard_results = []
        for idx, h in enumerate(HARD_EXAMPLES):
            pv = p_hard[idx]
            pred_idx = int(np.argmax(pv))
            conf = float(pv[pred_idx])
            hard_results.append(
                {
                    "text": h["text"],
                    "category": h["category"],
                    "expected": h["expected"],
                    "predicted": ID2LABEL[pred_idx],
                    "confidence": round(conf, 4),
                    "is_uncertain": bool(conf < 0.60),
                    "probabilities": {
                        "NEGATIVE": round(float(pv[0]), 4),
                        "NEUTRAL": round(float(pv[1]), 4),
                        "POSITIVE": round(float(pv[2]), 4),
                    },
                }
            )

        comparison[name] = {
            "model_dir": str(mdir),
            "model_size_mb": dir_size_mb(mdir),
            "batch_latency_ms_per_sample": lat_comb,
            "fitted_temperature": temp,
            "val_metrics": val_metrics,
            "val_calibration": {"before": val_cal_before, "after": val_cal_after},
            "test_combined_raw_calibration": compute_ece_brier_nll(p_comb_raw, y_comb),
            "test_combined": metrics_bundle(p_comb_cal, y_comb),
            "test_combined_confidence_buckets": confidence_buckets(p_comb_cal, y_comb),
            "test_amazon": metrics_bundle(p_amz_cal, y_amz),
            "test_sst5": metrics_bundle(p_sst_cal, y_sst),
            "hard_examples": hard_results,
        }

    # Model Selection strictly by Validation Macro F1
    best_name = max(comparison.keys(), key=lambda k: comparison[k]["val_metrics"]["macro_f1"])
    output = {"selected_by_val_macro_f1": best_name, "candidates": comparison}
    with open(OUT_DIR / "phase2_model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== MODEL SELECTION (BY VALIDATION MACRO F1): {best_name} ===")
    for k, v in comparison.items():
        tc = v["test_combined"]
        ta = v["test_amazon"]
        ts = v["test_sst5"]
        print(
            f"{k:24s} | val_f1={v['val_metrics']['macro_f1']:.4f} | "
            f"comb(acc={tc['accuracy']:.4f}, f1={tc['macro_f1']:.4f}, neu_f1={tc['per_class']['NEUTRAL']['f1-score']:.4f}, ece={tc['ece']:.4f}) | "
            f"amz_f1={ta['macro_f1']:.4f} | sst_f1={ts['macro_f1']:.4f} (neu={ts['per_class']['NEUTRAL']['f1-score']:.4f}) | "
            f"lat={v['batch_latency_ms_per_sample']}ms"
        )


if __name__ == "__main__":
    main()
