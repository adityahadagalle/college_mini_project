"""Phase 4: Multi-Engine Evaluation & Targeted Optimization (Phases 2, 3, 4, 5).

1. Sentiment: 40-example mixed/contrastive/negation/sarcasm/comparative policy evaluation.
2. ABSA: 30-sentence unseen multi-domain product review evaluation (v2.0.0 vs v1.0.0 ALSC).
3. Emotion: Full-validation bounded threshold optimization [0.15, 0.55] on emotion_v2.
4. Topics: Post-HTML-fix configuration sweep on 100 unseen OOD Amazon reviews.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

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
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path("backend").resolve()))

from app.datasets.emotion_dataset import DEFAULT_CALIBRATED_THRESHOLDS, GO_EMOTIONS_LABELS
from app.services.absa_service import absa_service
from app.services.emotion_service import emotion_service
from app.services.tf_inference import TFInferenceEngine, tf_engine
from app.services.topic_service import TopicDiscoveryService

OUT_DIR = Path("reports/phase4")

# 40 independently annotated examples covering mixed-review policy & hard linguistic phenomena
SENTIMENT_40_MIXED_HARD = [
    # Balanced mixed -> NEUTRAL (10)
    {"text": "The camera quality is surprisingly good, although the battery is disappointing.", "label": 1, "sub": "balanced_mixed"},
    {"text": "I expected better quality, but it works fine.", "label": 1, "sub": "balanced_mixed"},
    {"text": "The battery life is great, though the plastic quality feels cheap.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Sound quality is crisp, however Bluetooth connectivity drops constantly.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Fast shipping and nice packaging, yet the instructions are confusing.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Screen is bright and sharp, but the speakers are weak.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Comfortable fit for daily wear, although the strap feels flimsy.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Easy to set up in five minutes, but the mobile app crashes occasionally.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Good coffee flavor, though the carafe drips when pouring.", "label": 1, "sub": "balanced_mixed"},
    {"text": "Keyboard feels responsive, while the trackpad is a bit stiff.", "label": 1, "sub": "balanced_mixed"},
    # Positive-dominant contrastive -> POSITIVE (8)
    {"text": "The product is cheap, but the quality is excellent.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "The product is different from what I expected, but I love it.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "Delivery took an extra day, but the laptop itself is phenomenal.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "Slightly heavier than advertised, yet it runs every game smoothly and quietly.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "The manual is brief, however the blender crushes ice effortlessly and cleans easily.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "Pricey at first glance, but worth every penny for the build quality.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "Minor scuff on the outer box, nevertheless the monitor has zero dead pixels and gorgeous colors.", "label": 2, "sub": "pos_dominant_contrast"},
    {"text": "Not the sleekest design, but performance is rock solid and reliable.", "label": 2, "sub": "pos_dominant_contrast"},
    # Negative-dominant contrastive -> NEGATIVE (8)
    {"text": "Nice color, but the device stopped charging after three days.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "Arrived on time, however the screen was cracked out of the box.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "Looks sleek on the desk, yet it overheats and shuts down every ten minutes.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "The packaging was neat, but the product is completely defective and support ignored me.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "Good concept, unfortunately the motor burned out on the second use.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "Soft fabric, but the zipper broke immediately and seams are coming apart.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "Affordable price, yet totally unusable because it disconnects every minute.", "label": 0, "sub": "neg_dominant_contrast"},
    {"text": "Easy to assemble, however the chair wobbles dangerously and feels unsafe.", "label": 0, "sub": "neg_dominant_contrast"},
    # Negation, sarcasm, comparative, implicit (14)
    {"text": "The product is not broken.", "label": 1, "sub": "negation_neutral"},
    {"text": "Not bad at all, actually quite comfortable for long flights.", "label": 2, "sub": "litotes_positive"},
    {"text": "Not worth the money at all, total waste.", "label": 0, "sub": "negation_negative"},
    {"text": "I wouldn't recommend this router to anyone; constant dropouts.", "label": 0, "sub": "negation_negative"},
    {"text": "Doesn't leak, doesn't rattle, and keeps water cold for 24 hours.", "label": 2, "sub": "negation_positive"},
    {"text": "Oh great, another broken charger right out of the box, just what I needed!", "label": 0, "sub": "sarcasm_negative"},
    {"text": "Yeah, waiting three weeks for a missing cable was super fun.", "label": 0, "sub": "sarcasm_negative"},
    {"text": "Compared to the older model, this one loads twice as fast.", "label": 2, "sub": "comparative_positive"},
    {"text": "Much louder than my previous vacuum and picks up half as much dust.", "label": 0, "sub": "comparative_negative"},
    {"text": "Similar to last year's edition with a slightly different finish.", "label": 1, "sub": "comparative_neutral"},
    {"text": "The product is cheap and affordable.", "label": 2, "sub": "implicit_positive"},
    {"text": "The latest update noticeably improved page load speeds, cutting my daily workflow time in half.", "label": 2, "sub": "implicit_positive"},
    {"text": "The product arrived yesterday.", "label": 1, "sub": "factual_neutral"},
    {"text": "The service was acceptable, nothing special.", "label": 1, "sub": "genuine_neutral"},
]

# 30 unseen multi-domain product review sentences for ABSA
ABSA_30_UNSEEN = [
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
    {"text": "Picture quality is stunning, although the remote control feels flimsy.", "aspects": [("picture quality", "POSITIVE"), ("remote control", "NEGATIVE")]},
    {"text": "Suction power is impressive on carpets, but the dustbin is too small.", "aspects": [("suction power", "POSITIVE"), ("dustbin", "NEGATIVE")]},
    {"text": "The stainless steel finish looks sleek, yet fingerprints show up immediately.", "aspects": [("stainless steel finish", "POSITIVE"), ("fingerprints", "NEGATIVE")]},
    {"text": "Noise cancellation blocks subway noise well, while microphone clarity is poor.", "aspects": [("noise cancellation", "POSITIVE"), ("microphone clarity", "NEGATIVE")]},
    {"text": "Water pressure is strong and temperature control is accurate.", "aspects": [("water pressure", "POSITIVE"), ("temperature control", "POSITIVE")]},
    {"text": "Shipping was fast, however the power cord is way too short.", "aspects": [("shipping", "POSITIVE"), ("power cord", "NEGATIVE")]},
    {"text": "The touchscreen responds smoothly, but the hinge creaks when opened.", "aspects": [("touchscreen", "POSITIVE"), ("hinge", "NEGATIVE")]},
    {"text": "Coffee brews hot and fast, though the grinder makes a rattling noise.", "aspects": [("coffee", "POSITIVE"), ("grinder", "NEGATIVE")]},
    {"text": "Warranty service was unhelpful and the return process took three weeks.", "aspects": [("warranty service", "NEGATIVE"), ("return process", "NEGATIVE")]},
    {"text": "Ergonomic grip feels natural, yet the scroll wheel skips occasionally.", "aspects": [("ergonomic grip", "POSITIVE"), ("scroll wheel", "NEGATIVE")]},
    {"text": "Wi-Fi range covers the whole house, while the web interface is outdated.", "aspects": [("wi-fi range", "POSITIVE"), ("web interface", "NEGATIVE")]},
    {"text": "The mattress is firm and supportive, though it had a slight odor at first.", "aspects": [("mattress", "POSITIVE"), ("odor", "NEGATIVE")]},
    {"text": "Stitching is solid and the zipper glides smoothly.", "aspects": [("stitching", "POSITIVE"), ("zipper", "POSITIVE")]},
    {"text": "Auto-focus is snappy in daylight, but low-light performance is grainy.", "aspects": [("auto-focus", "POSITIVE"), ("low-light performance", "NEGATIVE")]},
    {"text": "The nonstick coating cleans effortlessly, whereas the handle gets warm.", "aspects": [("nonstick coating", "POSITIVE"), ("handle", "NEGATIVE")]},
    {"text": "Voice recognition understands accents accurately, yet speaker volume is low.", "aspects": [("voice recognition", "POSITIVE"), ("speaker volume", "NEGATIVE")]},
    {"text": "Storage capacity is generous and file transfer speed is blazing fast.", "aspects": [("storage capacity", "POSITIVE"), ("file transfer speed", "POSITIVE")]},
    {"text": "The tripod legs lock securely, although the ball head drifts slightly.", "aspects": [("tripod legs", "POSITIVE"), ("ball head", "NEGATIVE")]},
    {"text": "Color accuracy is great for photo editing, but viewing angles are narrow.", "aspects": [("color accuracy", "POSITIVE"), ("viewing angles", "NEGATIVE")]},
    {"text": "The manual is clear and assembly took under fifteen minutes.", "aspects": [("manual", "POSITIVE"), ("assembly", "POSITIVE")]},
]


def eval_sentiment_40() -> Dict[str, Any]:
    print("[Phase 2] Evaluating Sentiment on 40-example mixed/hard policy suite...", flush=True)
    fallback_eng = TFInferenceEngine(model_name="models/sentiment_distilbert_v2_amazon_sst")
    lbl2id = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
    id2lbl = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}

    def run(eng: TFInferenceEngine) -> Dict[str, Any]:
        texts = [x["text"] for x in SENTIMENT_40_MIXED_HARD]
        yt = [x["label"] for x in SENTIMENT_40_MIXED_HARD]
        res = eng.predict_batch(texts)
        yp = [lbl2id[r["sentiment"]] for r in res]
        by_sub: Dict[str, List[bool]] = {}
        misses = []
        for item, r, t, p in zip(SENTIMENT_40_MIXED_HARD, res, yt, yp):
            by_sub.setdefault(item["sub"], []).append(t == p)
            if t != p:
                misses.append({"text": item["text"], "sub": item["sub"], "expected": id2lbl[t], "predicted": id2lbl[p], "conf": r["confidence"]})
        return {
            "n": len(texts),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(yt, yp, labels=[0, 1, 2]).tolist(),
            "by_subcategory_acc": {k: round(sum(v) / len(v), 4) for k, v in by_sub.items()},
            "misses": misses,
        }

    return {"roberta_v3": run(tf_engine), "distilbert_v2": run(fallback_eng)}


def eval_absa_30() -> Dict[str, Any]:
    print("[Phase 3] Evaluating ABSA v2.0.0 vs v1.0.0 ALSC on 30 unseen multi-domain reviews...", flush=True)
    v1_dir = Path("models/absa/alsc_v1_backup")
    v1_tok = AutoTokenizer.from_pretrained(v1_dir, local_files_only=True)
    v1_mod = AutoModelForSequenceClassification.from_pretrained(v1_dir, local_files_only=True).to(absa_service.device)
    v1_mod.eval()

    def classify_v1(asp: str, txt: str) -> str:
        enc = v1_tok(asp, txt, return_tensors="pt", truncation=True, max_length=256).to(absa_service.device)
        with torch.no_grad():
            probs = torch.softmax(v1_mod(**enc).logits.float(), dim=1)[0].cpu().numpy()
        return ["NEGATIVE", "NEUTRAL", "POSITIVE"][int(probs.argmax())]

    tp2 = fp2 = fn2 = 0
    tp1 = fp1 = fn1 = 0
    missed_terms = []
    alsc_diffs = []

    for ex in ABSA_30_UNSEEN:
        spans = absa_service._extract_aspect_spans(ex["text"])
        gt = {(t.lower(), p) for t, p in ex["aspects"]}
        gt_terms = {t.lower() for t, _ in ex["aspects"]}
        pred_terms = {t.lower() for t, _, _ in spans}
        for m in sorted(gt_terms - pred_terms):
            missed_terms.append({"term": m, "text": ex["text"]})

        p2_set = set()
        p1_set = set()
        for t, _, _ in spans:
            pol2, _, _ = absa_service._classify_aspect_sentiment(t, ex["text"])
            pol1 = classify_v1(t, ex["text"])
            p2_set.add((t.lower(), pol2))
            p1_set.add((t.lower(), pol1))
            if pol1 != pol2:
                alsc_diffs.append({"text": ex["text"], "aspect": t, "v1_alsc": pol1, "v2_alsc": pol2})

        tp2 += len(p2_set & gt)
        fp2 += len(p2_set - gt)
        fn2 += len(gt - p2_set)
        tp1 += len(p1_set & gt)
        fp1 += len(p1_set - gt)
        fn1 += len(gt - p1_set)

    def prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
        p = round(tp / max(tp + fp, 1), 4)
        r = round(tp / max(tp + fn, 1), 4)
        f1 = round(2 * p * r / max(p + r, 1e-9), 4)
        return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    return {
        "n_sentences": len(ABSA_30_UNSEEN),
        "n_gt_aspects": sum(len(x["aspects"]) for x in ABSA_30_UNSEEN),
        "joint_v2": prf(tp2, fp2, fn2),
        "joint_with_v1_alsc": prf(tp1, fp1, fn1),
        "missed_terms": missed_terms,
        "alsc_v1_vs_v2_diffs": alsc_diffs,
    }


@torch.no_grad()
def eval_emotion_val_thresholds() -> Dict[str, Any]:
    print("[Phase 4] Optimizing Emotion v2 thresholds on GoEmotions Validation (5,426) -> Test (5,427)...", flush=True)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")

    def infer_split(split_name: str):
        sp = ds[split_name]
        texts = [ex["text"] for ex in sp]
        y = np.zeros((len(sp), 28), dtype=np.int32)
        for i, ex in enumerate(sp):
            for l in ex["labels"]:
                y[i, int(l)] = 1
        probs_list = []
        for i in range(0, len(texts), 64):
            enc = emotion_service.tokenizer(texts[i : i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(emotion_service.device)
            with torch.amp.autocast("cuda", enabled=(emotion_service.device.type == "cuda")):
                logits = emotion_service.model(**enc).logits.float()
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
        return y, np.concatenate(probs_list, axis=0)

    va_y, va_p = infer_split("validation")
    te_y, te_p = infer_split("test")

    # Bounded threshold optimization [0.15, 0.55] on validation only
    grid = np.arange(0.15, 0.56, 0.05)
    opt_th: Dict[str, float] = {}
    for j, lbl in enumerate(GO_EMOTIONS_LABELS):
        best_f1, best_t = -1.0, float(emotion_service.thresholds.get(lbl, 0.30))
        for t in grid:
            f1 = float(f1_score(va_y[:, j], (va_p[:, j] >= t).astype(np.int32), zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(round(t, 2))
        opt_th[lbl] = best_t

    def score_test(th_dict: Dict[str, float]) -> Dict[str, Any]:
        tv = np.array([float(th_dict[l]) for l in GO_EMOTIONS_LABELS], dtype=np.float32)
        yp = (te_p >= tv[None, :]).astype(np.int32)
        p, r, f, s = precision_recall_fscore_support(te_y, yp, average=None, zero_division=0)
        return {
            "micro_f1": round(float(f1_score(te_y, yp, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(te_y, yp, average="macro", zero_division=0)), 4),
            "hamming_loss": round(float(hamming_loss(te_y, yp)), 4),
            "mean_brier": round(float(np.mean([brier_score_loss(te_y[:, j], te_p[:, j]) for j in range(28)])), 4),
            "per_label_f1": {lbl: round(float(f[j]), 4) for j, lbl in enumerate(GO_EMOTIONS_LABELS)},
        }

    return {
        "default_thresholds_test": score_test({l: float(emotion_service.thresholds.get(l, 0.3)) for l in GO_EMOTIONS_LABELS}),
        "bounded_val_opt_thresholds": opt_th,
        "bounded_val_opt_test": score_test(opt_th),
    }


def eval_topics_post_html() -> Dict[str, Any]:
    print("[Phase 5] Evaluating Topic Discovery after HTML + stopword fix...", flush=True)
    # Reuse the 120 OOD corpus texts from phase4 audit or train.jsonl multi-category
    rows = [json.loads(line) for line in open("data/processed_sentiment_v2/train.jsonl", "r", encoding="utf-8")]
    by_cat: Dict[str, List[str]] = {}
    for r in rows:
        src = r.get("source", "")
        if src.startswith("amazon_2023_") and len(r["text"]) >= 50:
            by_cat.setdefault(src, []).append(r["text"])

    corpus = []
    for cat in sorted(by_cat):
        corpus.extend(by_cat[cat][:100])

    svc = TopicDiscoveryService.get_instance()
    emb = svc.encode_texts(corpus, batch_size=32)

    configs = [(5, 5), (10, 5), (10, 8), (10, 10), (15, 8)]
    runs = []
    for nc, mcs in configs:
        red = svc._reduce_dimensions(emb, n_components=nc, random_state=42)
        labels = svc._cluster_embeddings(red, min_cluster_size=mcs, min_samples=2)
        kw_map = svc._extract_c_tf_idf(corpus, labels, top_k=5)
        clusters = sorted(set(labels) - {-1})
        non_out = labels != -1
        sil = round(float(silhouette_score(red[non_out], labels[non_out])), 4) if len(clusters) >= 2 and np.sum(non_out) > len(clusters) else 0.0
        runs.append({
            "svd_components": nc,
            "min_cluster_size": mcs,
            "num_clusters": len(clusters),
            "outlier_ratio": round(float(np.mean(labels == -1)), 4),
            "silhouette": sil,
            "sample_keywords": {str(c): [w["word"] for w in kw_map.get(c, [])[:5]] for c in clusters[:6]},
        })
    return {"corpus_n": len(corpus), "configs": runs}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "phase2_sentiment_40": eval_sentiment_40(),
        "phase3_absa_30": eval_absa_30(),
        "phase4_emotion_val_opt": eval_emotion_val_thresholds(),
        "phase5_topics_post_html": eval_topics_post_html(),
    }
    out_path = OUT_DIR / "phase4_improvement_eval.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 improvement evaluation -> {out_path}")


if __name__ == "__main__":
    main()
