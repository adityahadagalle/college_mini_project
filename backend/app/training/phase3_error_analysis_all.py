"""Phase 3 Deep Error Analysis across ABSA, Emotion, and Topic Discovery.

Evaluates the currently deployed checkpoints on full held-out benchmarks and
multi-domain hard examples without modifying any existing checkpoints.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
    silhouette_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path("backend").resolve()))

from app.datasets.absa_dataset import ABSADatasetLoader, POLARITY_TO_ID
from app.datasets.emotion_dataset import (
    DEFAULT_CALIBRATED_THRESHOLDS,
    GO_EMOTIONS_LABELS,
)
from app.services.absa_service import ABSAService
from app.services.topic_service import TopicDiscoveryService

OUT_DIR = Path("reports/phase3")

ABSA_HARD_EXAMPLES = [
    {"text": "The battery life is great, but the plastic quality feels cheap.", "expected_aspects": ["battery life", "plastic quality"]},
    {"text": "Fast charging works well, though the screen brightness is disappointing.", "expected_aspects": ["fast charging", "screen brightness"]},
    {"text": "Delivery was delayed by a week and customer support never replied.", "expected_aspects": ["delivery", "customer support"]},
    {"text": "The product arrived yesterday.", "expected_aspects": []},
    {"text": "I love the build quality, camera, and audio, yet the price is too high.", "expected_aspects": ["build quality", "camera", "audio", "price"]},
    {"text": "The new update fixed the crash bug, although startup is still slow.", "expected_aspects": ["update", "startup"]},
]


def evaluate_absa(device: torch.device) -> Dict[str, Any]:
    print("\n=== [1/3] ABSA Error Analysis (Full MAMS Test + Hard Examples) ===", flush=True)
    loader = ABSADatasetLoader("data/mams")
    test_samples = loader.parse_xml(os.path.join("data/mams", "test.xml"))
    svc = ABSAService()

    # 1. ALSC on all ground-truth aspects in MAMS test
    y_true, y_pred, probs_all = [], [], []
    alsc_errors: List[Dict[str, Any]] = []
    for sample in test_samples:
        for asp in sample.aspects:
            pol, conf, probs = svc._classify_aspect_sentiment(asp.term, sample.text)
            gt_id = POLARITY_TO_ID[asp.polarity]
            pred_id = POLARITY_TO_ID[pol.lower()]
            y_true.append(gt_id)
            y_pred.append(pred_id)
            probs_all.append([probs["NEGATIVE"], probs["NEUTRAL"], probs["POSITIVE"]])
            if gt_id != pred_id and len(alsc_errors) < 25:
                alsc_errors.append(
                    {
                        "text": sample.text,
                        "aspect": asp.term,
                        "actual": asp.polarity.upper(),
                        "predicted": pol,
                        "confidence": conf,
                    }
                )

    alsc_acc = round(float(accuracy_score(y_true, y_pred)), 4)
    alsc_macro_f1 = round(float(f1_score(y_true, y_pred, average="macro")), 4)
    alsc_per_cls = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2])
    alsc_cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    # 2. ATE span extraction on full MAMS test (case-insensitive term match per sentence)
    tp = fp = fn = 0
    ate_errors: List[Dict[str, Any]] = []
    for sample in test_samples:
        pred_spans = svc._extract_aspect_spans(sample.text)
        pred_terms = {t.lower() for t, _, _ in pred_spans}
        gt_terms = {a.term.lower() for a in sample.aspects}
        tp += len(pred_terms & gt_terms)
        fp += len(pred_terms - gt_terms)
        fn += len(gt_terms - pred_terms)
        if (pred_terms != gt_terms) and len(ate_errors) < 20:
            ate_errors.append(
                {
                    "text": sample.text,
                    "gt_aspects": sorted(gt_terms),
                    "pred_aspects": sorted(pred_terms),
                    "missed": sorted(gt_terms - pred_terms),
                    "extra_fp": sorted(pred_terms - gt_terms),
                }
            )

    ate_p = round(tp / max(tp + fp, 1), 4)
    ate_r = round(tp / max(tp + fn, 1), 4)
    ate_f1 = round(2 * ate_p * ate_r / max(ate_p + ate_r, 1e-9), 4)

    # 3. Hard examples
    hard_res = []
    for ex in ABSA_HARD_EXAMPLES:
        spans = svc._extract_aspect_spans(ex["text"])
        aspects_out = []
        for term, s, e in spans:
            pol, conf, _ = svc._classify_aspect_sentiment(term, ex["text"])
            aspects_out.append({"term": term, "polarity": pol, "confidence": conf})
        hard_res.append({"text": ex["text"], "expected": ex["expected_aspects"], "predicted": aspects_out})

    return {
        "mams_test_sentences": len(test_samples),
        "mams_test_aspects": len(y_true),
        "ate": {"precision": ate_p, "recall": ate_r, "f1": ate_f1, "tp": tp, "fp": fp, "fn": fn},
        "alsc": {
            "accuracy": alsc_acc,
            "macro_f1": alsc_macro_f1,
            "per_class_f1": {
                "NEGATIVE": round(float(alsc_per_cls[0]), 4),
                "NEUTRAL": round(float(alsc_per_cls[1]), 4),
                "POSITIVE": round(float(alsc_per_cls[2]), 4),
            },
            "confusion_matrix": alsc_cm,
        },
        "sample_ate_errors": ate_errors[:10],
        "sample_alsc_errors": alsc_errors[:10],
        "hard_examples": hard_res,
    }


@torch.no_grad()
def evaluate_emotion(device: torch.device) -> Dict[str, Any]:
    print("\n=== [2/3] Emotion Error Analysis (Full GoEmotions Test Split) ===", flush=True)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
    texts = [ex["text"] for ex in ds]
    y_true = np.zeros((len(ds), 28), dtype=np.int32)
    for i, ex in enumerate(ds):
        for lbl in ex["labels"]:
            y_true[i, int(lbl)] = 1

    model_dir = Path("models/emotion")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).to(device)
    model.eval()

    meta = json.loads((model_dir / "emotion_metadata.json").read_text(encoding="utf-8"))
    cal_th = meta.get("calibrated_thresholds", DEFAULT_CALIBRATED_THRESHOLDS)
    th_vec = np.array([float(cal_th.get(lbl, 0.3)) for lbl in GO_EMOTIONS_LABELS], dtype=np.float32)

    probs_list = []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i : i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(**enc).logits.float()
        probs_list.append(torch.sigmoid(logits).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)

    y_pred = (probs >= th_vec[None, :]).astype(np.int32)
    micro_f1 = round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    h_loss = round(float(hamming_loss(y_true, y_pred)), 4)
    brier = round(float(np.mean([brier_score_loss(y_true[:, j], probs[:, j]) for j in range(28)])), 4)

    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    per_label = {}
    for j, lbl in enumerate(GO_EMOTIONS_LABELS):
        per_label[lbl] = {
            "precision": round(float(p_cls[j]), 4),
            "recall": round(float(r_cls[j]), 4),
            "f1": round(float(f_cls[j]), 4),
            "support": int(s_cls[j]),
            "threshold": float(th_vec[j]),
        }

    weakest = sorted(per_label.items(), key=lambda kv: kv[1]["f1"])[:8]
    return {
        "n_test": len(texts),
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "hamming_loss": h_loss,
        "mean_brier": brier,
        "weakest_8_labels": dict(weakest),
        "per_label": per_label,
    }


def evaluate_topics() -> Dict[str, Any]:
    print("\n=== [3/3] Topic Discovery Error Analysis (400 Real Amazon Reviews) ===", flush=True)
    rows = [json.loads(line) for line in open("data/processed_sentiment_v2/train.jsonl", "r", encoding="utf-8")]
    by_cat: Dict[str, List[str]] = {}
    for r in rows:
        src = r.get("source", "")
        if src.startswith("amazon_2023_") and len(r["text"]) >= 40:
            by_cat.setdefault(src, []).append(r["text"])

    corpus: List[str] = []
    cats: List[str] = []
    for cat in sorted(by_cat):
        sample_texts = by_cat[cat][:100]
        corpus.extend(sample_texts)
        cats.extend([cat] * len(sample_texts))

    svc = TopicDiscoveryService()
    emb = svc.encode_texts(corpus, batch_size=32)

    # Check current hyperparameters from topic_metadata.json (n_components=6, min_cluster_size=3, min_samples=1)
    svd = TruncatedSVD(n_components=6, random_state=42)
    reduced = svd.fit_transform(emb)
    clusterer = HDBSCAN(min_cluster_size=3, min_samples=1, metric="euclidean")
    labels = clusterer.fit_predict(reduced)

    n_clusters = len(set(labels) - {-1})
    outlier_ratio = round(float(np.mean(labels == -1)), 4)
    non_out = labels != -1
    sil = round(float(silhouette_score(reduced[non_out], labels[non_out])), 4) if n_clusters >= 2 and np.sum(non_out) > n_clusters else 0.0

    cluster_sizes = Counter(int(l) for l in labels if l != -1)
    return {
        "corpus_size": len(corpus),
        "categories": dict(Counter(cats)),
        "current_params": {"reducer": "TruncatedSVD(6)", "min_cluster_size": 3, "min_samples": 1},
        "num_clusters": n_clusters,
        "outlier_ratio": outlier_ratio,
        "silhouette_non_outlier": sil,
        "top_10_cluster_sizes": cluster_sizes.most_common(10),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "absa": evaluate_absa(device),
        "emotion": evaluate_emotion(device),
        "topics": evaluate_topics(),
    }
    out_path = OUT_DIR / "phase3_error_analysis_baseline.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 baseline error analysis to {out_path}")


if __name__ == "__main__":
    main()
