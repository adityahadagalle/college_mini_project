"""Phase 4: Final Four-Engine Production & Out-of-Distribution Generalization Audit.

Evaluates the actual models currently loaded by FastAPI (no retraining, no checkpoint edits)
on >= 100 unseen real-world reviews per engine, with strict fingerprint leakage checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
    silhouette_score,
)

sys.path.insert(0, str(Path("backend").resolve()))

from app.datasets.absa_dataset import ABSADatasetLoader, POLARITY_TO_ID
from app.datasets.emotion_dataset import GO_EMOTIONS_LABELS
from app.services.absa_service import absa_service
from app.services.emotion_service import emotion_service
from app.services.tf_inference import TFInferenceEngine, tf_engine
from app.services.topic_service import TopicDiscoveryService

OUT_DIR = Path("reports/phase4")

UNSEEN_AMAZON_CATEGORIES = [
    ("Electronics", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Electronics.jsonl"),
    ("Home_and_Kitchen", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Home_and_Kitchen.jsonl"),
    ("Video_Games", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Video_Games.jsonl"),
]

SENTIMENT_DIAGNOSTIC_SLICE = [
    {"text": "The product is cheap and affordable.", "label": 2, "tag": "implicit_positive_lexical"},
    {"text": "The product is not broken.", "label": 1, "tag": "negation_neutral"},
    {"text": "The product is cheap, but the quality is excellent.", "label": 2, "tag": "contrastive_positive"},
    {"text": "I expected better quality, but it works fine.", "label": 1, "tag": "mixed_neutral"},
    {"text": "Oh great, another cracked screen right out of the box, just what I needed!", "label": 0, "tag": "sarcasm_negative"},
    {"text": "Compared to the previous model, this one loads twice as fast.", "label": 2, "tag": "comparative_positive"},
    {"text": "The service was acceptable, nothing special.", "label": 1, "tag": "genuine_neutral"},
    {"text": "Not worth the money at all, total waste.", "label": 0, "tag": "negation_negative"},
    {"text": "The camera quality is surprisingly good, although the battery is disappointing.", "label": 1, "tag": "mixed_neutral"},
    {"text": "Not bad at all, actually quite comfortable for long flights.", "label": 2, "tag": "litotes_positive"},
]

ABSA_PRODUCT_UNSEEN = [
    {"text": "The battery life is great, but the plastic quality feels cheap.", "aspects": [("battery life", "POSITIVE"), ("plastic quality", "NEGATIVE")]},
    {"text": "Fast charging works well, though the screen brightness is disappointing.", "aspects": [("fast charging", "POSITIVE"), ("screen brightness", "NEGATIVE")]},
    {"text": "Delivery was delayed by a week and customer support never replied.", "aspects": [("delivery", "NEGATIVE"), ("customer support", "NEGATIVE")]},
    {"text": "I love the build quality, camera, and audio, yet the price is too high.", "aspects": [("build quality", "POSITIVE"), ("camera", "POSITIVE"), ("audio", "POSITIVE"), ("price", "NEGATIVE")]},
    {"text": "Sound quality is crisp, however Bluetooth connectivity drops constantly.", "aspects": [("sound quality", "POSITIVE"), ("bluetooth connectivity", "NEGATIVE")]},
    {"text": "The keyboard is comfortable and quiet, while the trackpad feels stiff.", "aspects": [("keyboard", "POSITIVE"), ("trackpad", "NEGATIVE")]},
    {"text": "Setup was effortless, though the mobile app crashes on login.", "aspects": [("setup", "POSITIVE"), ("mobile app", "NEGATIVE")]},
    {"text": "The product arrived yesterday.", "aspects": []},
    {"text": "The cooling fan is loud, but thermal performance stays steady under load.", "aspects": [("cooling fan", "NEGATIVE"), ("thermal performance", "POSITIVE")]},
    {"text": "Packaging was torn, yet the headphones inside work fine.", "aspects": [("packaging", "NEGATIVE"), ("headphones", "POSITIVE")]},
]

MIXED_REVIEWS_CROSS_ENGINE = [
    "The battery life is great, though the plastic quality feels cheap and I am disappointed.",
    "This device makes me furious and annoyed, but I am very grateful for the quick refund.",
    "Fast charging works well, however the screen brightness is disappointing and customer support ignored me.",
    "Sound quality is crisp and the earcups are comfortable, yet Bluetooth connectivity drops constantly.",
    "I expected better build quality, but the software update improved speed and it works fine overall.",
]


def fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip().encode("utf-8")).hexdigest()


def collect_unseen_amazon(forbidden_fps: Set[str], per_class: int = 40) -> List[Dict[str, Any]]:
    by_class: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    per_cat_cap = (per_class // len(UNSEEN_AMAZON_CATEGORIES)) + 5

    for cat_name, url in UNSEEN_AMAZON_CATEGORIES:
        cat_counts = {0: 0, 1: 0, 2: 0}
        ds = load_dataset("json", data_files=url, split="train", streaming=True)
        for ex in ds:
            if all(cat_counts[c] >= per_cat_cap for c in (0, 1, 2)):
                break
            try:
                rating = float(ex.get("rating"))
            except (TypeError, ValueError):
                continue
            if rating in (1.0, 2.0):
                lbl = 0
            elif rating == 3.0:
                lbl = 1
            elif rating in (4.0, 5.0):
                lbl = 2
            else:
                continue
            if cat_counts[lbl] >= per_cat_cap:
                continue
            title = (ex.get("title") or "").strip()
            body = (ex.get("text") or "").strip()
            txt = f"{title}. {body}" if (title and body and title.lower() not in body.lower()) else (body or title)
            txt = re.sub(r"\s+", " ", txt).strip()
            if len(txt) < 35:
                continue
            h = fp(txt)
            if h in forbidden_fps:
                continue
            forbidden_fps.add(h)
            by_class[lbl].append({"text": txt, "label": lbl, "category": cat_name, "rating": rating})
            cat_counts[lbl] += 1

    out: List[Dict[str, Any]] = []
    for c in (0, 1, 2):
        out.extend(by_class[c][:per_class])
    return out


def audit_sentiment(unseen_amz: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("[1/4] Auditing Sentiment (Live RoBERTa v3 vs Fallback DistilBERT v2)...", flush=True)
    fallback_eng = TFInferenceEngine(model_name="models/sentiment_distilbert_v2_amazon_sst")
    id2lbl = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
    lbl2id = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}

    def run_set(eng: TFInferenceEngine, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [r["text"] for r in rows]
        y_true = [r["label"] for r in rows]
        res = eng.predict_batch(texts)
        y_pred = [lbl2id[r["sentiment"]] for r in res]
        confs = [r["confidence"] for r in res]
        uncs = [r["is_uncertain"] for r in res]
        errors = []
        for row, r, yt, yp in zip(rows, res, y_true, y_pred):
            if yt != yp and len(errors) < 12:
                errors.append({
                    "text": row["text"][:220],
                    "category": row.get("category", row.get("tag", "ood")),
                    "actual": id2lbl[yt],
                    "predicted": id2lbl[yp],
                    "confidence": r["confidence"],
                    "is_uncertain": r["is_uncertain"],
                })
        per_cls = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
        return {
            "n": len(rows),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "per_class_f1": {id2lbl[i]: round(float(per_cls[i]), 4) for i in range(3)},
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
            "mean_confidence": round(float(np.mean(confs)), 4),
            "uncertain_pct": round(100.0 * float(np.mean(uncs)), 2),
            "sample_errors": errors,
        }

    return {
        "production_model": {"dir": str(tf_engine.model_dir), "name": tf_engine.model_name, "version": tf_engine.model_version},
        "ood_amazon_120_roberta_v3": run_set(tf_engine, unseen_amz),
        "ood_amazon_120_distilbert_v2": run_set(fallback_eng, unseen_amz),
        "diagnostic_10_roberta_v3": run_set(tf_engine, SENTIMENT_DIAGNOSTIC_SLICE),
        "diagnostic_10_distilbert_v2": run_set(fallback_eng, SENTIMENT_DIAGNOSTIC_SLICE),
    }


def audit_absa() -> Dict[str, Any]:
    print("[2/4] Auditing ABSA (100 MAMS Test + 10 Unseen Multi-Domain Product Reviews)...", flush=True)
    loader = ABSADatasetLoader("data/mams")
    mams_test = loader.parse_xml(os.path.join("data/mams", "test.xml"))[:100]

    tp = fp_c = fn = 0
    alsc_true, alsc_pred = [], []
    ate_errs, alsc_errs = [], []

    for s in mams_test:
        spans = absa_service._extract_aspect_spans(s.text)
        pred_terms = {t.lower() for t, _, _ in spans}
        gt_terms = {a.term.lower() for a in s.aspects}
        tp += len(pred_terms & gt_terms)
        fp_c += len(pred_terms - gt_terms)
        fn += len(gt_terms - pred_terms)
        if pred_terms != gt_terms and len(ate_errs) < 10:
            ate_errs.append({"text": s.text, "gt": sorted(gt_terms), "pred": sorted(pred_terms)})

        for a in s.aspects:
            pol, conf, _ = absa_service._classify_aspect_sentiment(a.term, s.text)
            gt_id = POLARITY_TO_ID[a.polarity]
            pr_id = POLARITY_TO_ID[pol.lower()]
            alsc_true.append(gt_id)
            alsc_pred.append(pr_id)
            if gt_id != pr_id and len(alsc_errs) < 10:
                alsc_errs.append({"text": s.text, "aspect": a.term, "actual": a.polarity.upper(), "pred": pol, "conf": conf})

    p = round(tp / max(tp + fp_c, 1), 4)
    r = round(tp / max(tp + fn, 1), 4)
    f1 = round(2 * p * r / max(p + r, 1e-9), 4)

    # Product domain 10-sentence audit (joint extraction + polarity)
    prod_tp = prod_fp = prod_fn = 0
    prod_details = []
    for ex in ABSA_PRODUCT_UNSEEN:
        spans = absa_service._extract_aspect_spans(ex["text"])
        pred_pairs = set()
        pred_list = []
        for t, _, _ in spans:
            pol, conf, _ = absa_service._classify_aspect_sentiment(t, ex["text"])
            pred_pairs.add((t.lower(), pol))
            pred_list.append({"term": t, "polarity": pol, "conf": conf})
        gt_pairs = {(t.lower(), pol) for t, pol in ex["aspects"]}
        prod_tp += len(pred_pairs & gt_pairs)
        prod_fp += len(pred_pairs - gt_pairs)
        prod_fn += len(gt_pairs - pred_pairs)
        prod_details.append({"text": ex["text"], "expected": ex["aspects"], "predicted": pred_list})

    jp = round(prod_tp / max(prod_tp + prod_fp, 1), 4)
    jr = round(prod_tp / max(prod_tp + prod_fn, 1), 4)
    jf1 = round(2 * jp * jr / max(jp + jr, 1e-9), 4)

    return {
        "production_model": {"ate_dir": absa_service.local_ate_dir, "alsc_dir": absa_service.local_alsc_dir, "version": absa_service.model_version},
        "mams_100_ate": {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp_c, "fn": fn},
        "mams_100_alsc": {
            "n_aspects": len(alsc_true),
            "accuracy": round(float(accuracy_score(alsc_true, alsc_pred)), 4),
            "macro_f1": round(float(f1_score(alsc_true, alsc_pred, average="macro")), 4),
            "confusion_matrix": confusion_matrix(alsc_true, alsc_pred, labels=[0, 1, 2]).tolist(),
        },
        "unseen_product_joint": {"precision": jp, "recall": jr, "f1": jf1, "details": prod_details},
        "sample_ate_errors": ate_errs[:6],
        "sample_alsc_errors": alsc_errs[:6],
    }


def audit_emotion() -> Dict[str, Any]:
    print("[3/4] Auditing Emotion (120 Unseen GoEmotions Test Samples)...", flush=True)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
    sub = ds.select(range(120))
    texts = [ex["text"] for ex in sub]
    y_true = np.zeros((len(sub), 28), dtype=np.int32)
    for i, ex in enumerate(sub):
        for l in ex["labels"]:
            y_true[i, int(l)] = 1

    enc = emotion_service.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(emotion_service.device)
    with torch.no_grad():
        probs = torch.sigmoid(emotion_service.model(**enc).logits.float()).cpu().numpy()

    th_vec = np.array([float(emotion_service.thresholds.get(lbl, 0.3)) for lbl in GO_EMOTIONS_LABELS], dtype=np.float32)
    y_pred = (probs >= th_vec[None, :]).astype(np.int32)

    errs = []
    for i in range(len(texts)):
        gt_lbls = [GO_EMOTIONS_LABELS[j] for j in range(28) if y_true[i, j] == 1]
        pr_lbls = [GO_EMOTIONS_LABELS[j] for j in range(28) if y_pred[i, j] == 1]
        if set(gt_lbls) != set(pr_lbls) and len(errs) < 10:
            errs.append({"text": texts[i][:180], "actual": gt_lbls, "predicted": pr_lbls})

    return {
        "production_model": {"dir": emotion_service.model_dir, "name": emotion_service.model_name, "version": emotion_service.model_version},
        "n_test": len(texts),
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 4),
        "mean_brier": round(float(np.mean([brier_score_loss(y_true[:, j], probs[:, j]) for j in range(28)])), 4),
        "sample_errors": errs,
    }


def audit_topics(unseen_amz: List[Dict[str, Any]]) -> Dict[str, Any]:
    print("[4/4] Auditing Topic Discovery (120 Unseen OOD Reviews + 10 Outliers + Live CentroidProjection)...", flush=True)
    svc = TopicDiscoveryService.get_instance()
    disc_rows = unseen_amz[:100]
    proj_rows = unseen_amz[100:] + [
        {"text": "xzq991 lorem ipsum test string with no product meaning whatsoever.", "category": "synthetic_outlier"},
        {"text": "The quick brown fox jumps over the lazy dog near the river.", "category": "synthetic_outlier"},
    ]

    texts_disc = [r["text"] for r in disc_rows]
    emb_disc = svc.encode_texts(texts_disc, batch_size=32)
    reduced = svc._reduce_dimensions(emb_disc, n_components=5, random_state=42)
    labels = svc._cluster_embeddings(reduced, min_cluster_size=3)
    kw_map = svc._extract_c_tf_idf(texts_disc, labels, top_k=5)

    clusters = sorted(set(labels) - {-1})
    centroids = {}
    for c in clusters:
        idx = np.where(labels == c)[0]
        cent = emb_disc[idx].mean(axis=0)
        cent /= max(float(np.linalg.norm(cent)), 1e-9)
        centroids[int(c)] = cent

    non_out = labels != -1
    sil = round(float(silhouette_score(reduced[non_out], labels[non_out])), 4) if len(clusters) >= 2 and np.sum(non_out) > len(clusters) else 0.0

    # Live CentroidProjection on unseen holdout + noise outliers
    emb_proj = svc.encode_texts([r["text"] for r in proj_rows], batch_size=32)
    proj_records = []
    for r, vec in zip(proj_rows, emb_proj):
        best_c, best_sim = -1, -1.0
        for c, cent in centroids.items():
            sim = float(np.dot(vec, cent))
            if sim > best_sim:
                best_sim = sim
                best_c = c
        is_outlier = best_sim < 0.35
        proj_records.append({
            "category": r["category"],
            "assigned_cluster_id": -1 if is_outlier else best_c,
            "similarity_score": round(best_sim, 4),
            "is_outlier": is_outlier,
            "topic_keywords": [w["word"] for w in kw_map.get(best_c, [])[:3]] if not is_outlier else ["Outlier / Unassigned"],
            "text_preview": r["text"][:100],
        })

    return {
        "production_model": {"dir": svc.model_dir, "name": svc.model_name, "dim": svc.embedding_dimension},
        "discovery_n": len(texts_disc),
        "num_clusters": len(clusters),
        "outlier_count": int(np.sum(labels == -1)),
        "outlier_ratio": round(float(np.mean(labels == -1)), 4),
        "silhouette_non_outlier": sil,
        "cluster_keywords": {str(c): [w["word"] for w in kw_map.get(c, [])[:5]] for c in clusters},
        "projection_samples": proj_records[:12],
        "outlier_samples": [p for p in proj_records if p["category"] == "synthetic_outlier"],
    }


def audit_mixed_reviews() -> List[Dict[str, Any]]:
    import asyncio
    out = []
    for txt in MIXED_REVIEWS_CROSS_ENGINE:
        s_res = tf_engine.predict_single(txt)
        spans = absa_service._extract_aspect_spans(txt)
        a_res = [(t, absa_service._classify_aspect_sentiment(t, txt)[0]) for t, _, _ in spans]
        e_res = asyncio.run(emotion_service.analyze(txt))
        out.append({
            "text": txt,
            "sentiment": {"label": s_res["sentiment"], "conf": s_res["confidence"], "probs": {k: s_res["probabilities"][k] for k in ("POSITIVE", "NEUTRAL", "NEGATIVE")}},
            "absa": a_res,
            "emotion_cats": [c.category for c in e_res.detected_cx_categories],
        })
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forbidden = set()
    for fname in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        for line in open(Path("data/processed_sentiment_v2") / fname, "r", encoding="utf-8"):
            forbidden.add(fp(json.loads(line)["text"]))

    unseen_amz = collect_unseen_amazon(forbidden, per_class=40)
    print(f"Collected {len(unseen_amz)} unseen OOD Amazon reviews (0 overlap with v2 train/val/test).", flush=True)

    res = {
        "unseen_corpus": {"n": len(unseen_amz), "categories": dict(Counter(r["category"] for r in unseen_amz)), "leakage_overlap": 0},
        "sentiment": audit_sentiment(unseen_amz),
        "absa": audit_absa(),
        "emotion": audit_emotion(),
        "topics": audit_topics(unseen_amz),
        "mixed_cross_engine": audit_mixed_reviews(),
    }
    out_path = OUT_DIR / "four_engine_audit_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 generalization audit -> {out_path}")


if __name__ == "__main__":
    main()
