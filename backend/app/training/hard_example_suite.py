"""Phase 6: Dedicated Hard Example & Diagnostic Evaluation Suite.

Covers strong negative, strong positive, genuine neutral, mixed sentiment, negation,
sarcasm, comparisons, factual statements, e-commerce complaints, product praise,
delivery complaints, quality complaints, and general conversational English.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HARD_EXAMPLES: List[Dict[str, Any]] = [
    {"text": "The product is cheap and affordable.", "category": "product_praise_lexical_trap", "expected": "POSITIVE"},
    {"text": "The product is not broken.", "category": "negation_neutral_or_mild", "expected": "NEUTRAL"},
    {"text": "The product is cheap, but the quality is excellent.", "category": "contrastive_positive", "expected": "POSITIVE"},
    {"text": "The product is different from what I expected, but I love it.", "category": "contrastive_positive", "expected": "POSITIVE"},
    {"text": "The latest update noticeably improved page load speeds, cutting my daily workflow time in half.", "category": "product_praise_software", "expected": "POSITIVE"},
    {"text": "The product arrived yesterday.", "category": "factual_statement", "expected": "NEUTRAL"},
    {"text": "I expected better quality, but it works fine.", "category": "mixed_sentiment", "expected": "NEUTRAL"},
    {"text": "The product is excellent.", "category": "strong_positive", "expected": "POSITIVE"},
    {"text": "The product stopped working after two days.", "category": "quality_complaint", "expected": "NEGATIVE"},
    {"text": "The service was acceptable, nothing special.", "category": "genuine_neutral", "expected": "NEUTRAL"},
    {"text": "The camera quality is surprisingly good, although the battery is disappointing.", "category": "mixed_sentiment", "expected": "NEUTRAL"},
    {"text": "Oh great, another cracked screen right out of the box—just what I needed.", "category": "sarcasm", "expected": "NEGATIVE"},
    {"text": "Delivery was delayed by a week and the outer box was crushed.", "category": "delivery_complaint", "expected": "NEGATIVE"},
    {"text": "Compared to the previous generation, this model has slightly better grip and the same battery life.", "category": "comparison_neutral_or_mild", "expected": "NEUTRAL"},
    {"text": "I have been using this desk lamp for a month and it does what it says on the label.", "category": "conversational_neutral", "expected": "NEUTRAL"},
    {"text": "Worst purchase I have made all year; complete waste of money.", "category": "strong_negative", "expected": "NEGATIVE"},
    {"text": "Not bad at all, actually quite comfortable for long flights.", "category": "negation_positive", "expected": "POSITIVE"},
    {"text": "The manual contains 24 pages and lists three operating modes.", "category": "factual_statement", "expected": "NEUTRAL"},
]

ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}


@torch.no_grad()
def evaluate_hard_suite(
    model_dir: Path,
    temperature: float = 1.0,
    uncertainty_threshold: float = 0.60,
    max_length: int = 256,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    texts = [ex["text"] for ex in HARD_EXAMPLES]
    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    logits = model(**enc).logits.float()
    probs = F.softmax(logits / max(temperature, 1e-6), dim=-1).cpu().numpy()

    rows = []
    correct = 0
    for ex, p in zip(HARD_EXAMPLES, probs):
        pred_idx = int(np.argmax(p))
        pred_lbl = ID2LABEL[pred_idx]
        conf = float(p[pred_idx])
        is_match = pred_lbl == ex["expected"]
        if is_match:
            correct += 1
        rows.append(
            {
                "text": ex["text"],
                "category": ex["category"],
                "expected": ex["expected"],
                "predicted": pred_lbl,
                "correct": is_match,
                "confidence": round(conf, 4),
                "is_uncertain": bool(conf < uncertainty_threshold),
                "probabilities": {
                    "NEGATIVE": round(float(p[0]), 4),
                    "NEUTRAL": round(float(p[1]), 4),
                    "POSITIVE": round(float(p[2]), 4),
                },
            }
        )

    return {
        "model_dir": str(model_dir),
        "temperature": temperature,
        "uncertainty_threshold": uncertainty_threshold,
        "accuracy": round(correct / len(HARD_EXAMPLES), 4),
        "correct_count": correct,
        "total": len(HARD_EXAMPLES),
        "examples": rows,
    }


if __name__ == "__main__":
    import sys

    m_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models/sentiment_distilbert_v2_amazon_sst")
    cal_path = m_dir / "calibration_config.json"
    temp = 1.0
    thr = 0.60
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        temp = float(cal.get("temperature", 1.0))
        thr = float(cal.get("uncertainty_threshold", 0.60))
    res = evaluate_hard_suite(m_dir, temperature=temp, uncertainty_threshold=thr)
    print(json.dumps(res, indent=2))
