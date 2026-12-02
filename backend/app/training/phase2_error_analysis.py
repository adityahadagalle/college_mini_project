"""Phase 1 & Phase 2: Independent checkpoint audit & deep neutral/generalization error analysis."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path("data/processed_sentiment")
MODEL_DIR = Path("models/sentiment_distilbert_v2_amazon_sst")
OUT_DIR = Path("reports/sentiment_phase2")
ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@torch.no_grad()
def infer_probs(model_dir: Path, rows: List[Dict[str, Any]], temperature: float = 1.4522) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    texts = [r["text"] for r in rows]
    all_probs = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(**enc).logits.float()
        probs = F.softmax(logits / temperature, dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def categorize_error(text: str, true_l: int, pred_l: int, probs: np.ndarray, source: str) -> str:
    t_low = text.lower()
    if re.search(r"\b(but|although|however|though|yet|despite)\b", t_low):
        return "contrastive_or_mixed"
    if re.search(r"\b(not|never|no|none|neither|isn't|doesn't|aren't|won't|can't|cannot|didn't|don't)\b", t_low):
        return "negation"
    if len(text.split()) < 10:
        return "short_sentence"
    if len(text.split()) >= 40:
        return "long_review"
    if float(np.max(probs)) < 0.60:
        return "ambiguous_low_confidence"
    if source == "sst5" and true_l == 1:
        return "sst5_neutral_subjectivity"
    if source.startswith("amazon") and true_l == 1:
        return "amazon_3star_mixed_or_noisy"
    return "domain_or_lexical_cue"


def infer_likely_reason(cat: str, true_l: int, pred_l: int, source: str) -> str:
    if cat == "sst5_neutral_subjectivity":
        return "SST-5 label 2 contains literary/sarcastic/evaluative movie fragments with high annotator subjectivity."
    if cat == "amazon_3star_mixed_or_noisy":
        return "Amazon 3-star reviews frequently contain strong complaints or praise despite a middle rating."
    if cat == "contrastive_or_mixed":
        return "Contrastive clause ('but'/'however') splits polarity across clauses; classifier anchors on stronger clause."
    if cat == "negation":
        return "Negation scope alters sentiment polarity of positive/negative lexical anchors."
    if cat == "short_sentence":
        return "Short fragment lacks sufficient contextual cues for 3-way disambiguation."
    if cat == "long_review":
        return "Multi-sentence review mixes positive and negative aspects; truncation/pooling dilutes neutral balance."
    if cat == "ambiguous_low_confidence":
        return "Model probability mass is spread across classes (low confidence < 0.60), indicating genuine ambiguity."
    return "Strong positive/negative lexical tokens override nuanced or neutral context."


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal_path = MODEL_DIR / "calibration_config.json"
    temp = 1.4522
    if cal_path.exists():
        temp = float(json.loads(cal_path.read_text(encoding="utf-8")).get("temperature", 1.4522))

    splits = {
        "val": load_jsonl(DATA_DIR / "val.jsonl"),
        "test_combined": load_jsonl(DATA_DIR / "test.jsonl"),
        "test_amazon": load_jsonl(DATA_DIR / "test_amazon.jsonl"),
        "test_sst5": load_jsonl(DATA_DIR / "test_sst.jsonl"),
    }

    reproduced = {}
    test_probs_comb = None
    for name, rows in splits.items():
        probs = infer_probs(MODEL_DIR, rows, temperature=temp)
        if name == "test_combined":
            test_probs_comb = probs
        labels = np.array([int(r["label"]) for r in rows])
        preds = np.argmax(probs, axis=1)
        rep = classification_report(
            labels, preds, labels=[0, 1, 2], target_names=["NEGATIVE", "NEUTRAL", "POSITIVE"], output_dict=True, zero_division=0
        )
        reproduced[name] = {
            "n": len(rows),
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
            "weighted_f1": round(float(f1_score(labels, preds, average="weighted")), 4),
            "per_class_f1": {k: round(float(rep[k]["f1-score"]), 4) for k in ("NEGATIVE", "NEUTRAL", "POSITIVE")},
            "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist(),
        }

    # Deep error analysis on combined test set
    assert test_probs_comb is not None
    rows = splits["test_combined"]
    error_records: List[Dict[str, Any]] = []
    pair_counts = Counter()
    cat_counts = Counter()

    for i, r in enumerate(rows):
        true_l = int(r["label"])
        p_vec = test_probs_comb[i]
        pred_l = int(np.argmax(p_vec))
        if true_l == pred_l:
            continue
        pair = f"{ID2LABEL[true_l]}_to_{ID2LABEL[pred_l]}"
        cat = categorize_error(r["text"], true_l, pred_l, p_vec, r["source"])
        pair_counts[pair] += 1
        cat_counts[cat] += 1
        error_records.append(
            {
                "text": r["text"],
                "actual_label": ID2LABEL[true_l],
                "predicted_label": ID2LABEL[pred_l],
                "probabilities": {
                    "NEGATIVE": round(float(p_vec[0]), 4),
                    "NEUTRAL": round(float(p_vec[1]), 4),
                    "POSITIVE": round(float(p_vec[2]), 4),
                },
                "source": r["source"],
                "raw_label": r["raw_label"],
                "error_pair": pair,
                "error_category": cat,
                "likely_reason": infer_likely_reason(cat, true_l, pred_l, r["source"]),
            }
        )

    # Sample top representative errors per pair (max 8 per pair)
    sampled_errors: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in sorted(error_records, key=lambda x: max(x["probabilities"].values()), reverse=True):
        if len(sampled_errors[rec["error_pair"]]) < 8:
            sampled_errors[rec["error_pair"]].append(rec)

    out = {
        "reproduced_metrics": reproduced,
        "total_test_errors": len(error_records),
        "error_pair_counts": dict(pair_counts),
        "error_category_counts": dict(cat_counts),
        "representative_errors_by_pair": dict(sampled_errors),
    }
    with open(OUT_DIR / "phase1_2_audit_and_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Phase 1-2 audit & error analysis complete!")
    print("Reproduced test_combined:", reproduced["test_combined"])
    print("Error pair counts:", dict(pair_counts))
    print("Error category counts:", dict(cat_counts))


if __name__ == "__main__":
    main()
