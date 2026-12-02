"""Phase 5: Independent Production Readiness & Large-Scale OOD Validation (Read-Only).

No retraining, no checkpoint edits. Evaluates the live singleton engines on:
- 300 fresh unseen OOD Amazon Reviews 2023 (0 overlap with v2 train/val/test)
- Full MAMS-ATSA Test (500 sentences / 1,336 aspects)
- Full GoEmotions Test (5,427 samples)
- Topic Discovery on 300 unseen OOD reviews (HTML-clean + silhouette/outliers/projection)
- Cold-start vs warm latency, throughput, VRAM, RAM
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import psutil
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

OUT_DIR = Path("reports/phase5")

OOD_CATEGORIES = [
    ("Office_Products", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Office_Products.jsonl"),
    ("Sports_and_Outdoors", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Sports_and_Outdoors.jsonl"),
    ("Tools_and_Home_Improvement", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Tools_and_Home_Improvement.jsonl"),
]


def fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip().encode("utf-8")).hexdigest()


def collect_ood_300(forbidden: Set[str], per_class: int = 100) -> List[Dict[str, Any]]:
    by_class: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    per_cat_cap = (per_class // len(OOD_CATEGORIES)) + 5

    for cat_name, url in OOD_CATEGORIES:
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
            if len(txt) < 40:
                continue
            h = fp(txt)
            if h in forbidden:
                continue
            forbidden.add(h)
            by_class[lbl].append({"text": txt, "label": lbl, "category": cat_name, "rating": rating})
            cat_counts[lbl] += 1

    out: List[Dict[str, Any]] = []
    for c in (0, 1, 2):
        out.extend(by_class[c][:per_class])
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())

    # 1. Measure Cold-Start Load Times
    t_s0 = time.perf_counter()
    from app.services.tf_inference import tf_engine
    t_s1 = time.perf_counter()

    from app.services.absa_service import absa_service
    t_a1 = time.perf_counter()

    from app.services.emotion_service import emotion_service
    t_e1 = time.perf_counter()

    from app.services.topic_service import TopicDiscoveryService, normalize_text
    topic_svc = TopicDiscoveryService.get_instance()
    t_t1 = time.perf_counter()

    cold_load = {
        "sentiment_s": round(t_s1 - t_s0, 3),
        "absa_s": round(t_a1 - t_s1, 3),
        "emotion_s": round(t_e1 - t_a1, 3),
        "topic_s": round(t_t1 - t_e1, 3),
        "total_ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "gpu_vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0,
    }

    # Verify loaded metadata & versions
    loaded_check = {
        "sentiment": {"dir": str(tf_engine.model_dir), "name": tf_engine.model_name, "version": tf_engine.model_version, "temp": tf_engine.temperature, "thr": tf_engine.uncertainty_threshold},
        "absa": {"ate_dir": absa_service.local_ate_dir, "alsc_dir": absa_service.local_alsc_dir, "version": absa_service.model_version},
        "emotion": {"dir": emotion_service.model_dir, "version": emotion_service.model_version, "anger_th": emotion_service.thresholds.get("anger"), "neutral_th": emotion_service.thresholds.get("neutral")},
        "topics": {"dir": topic_svc.model_dir, "name": topic_svc.model_name, "html_norm_test": normalize_text("A<br />B&amp;C")},
    }
    print("Loaded Checkpoints:", json.dumps(loaded_check, indent=2), flush=True)

    # 2. Collect 300 fresh unseen OOD Amazon reviews (Office, Sports, Tools)
    forbidden: Set[str] = set()
    for fname in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        for line in open(Path("data/processed_sentiment_v2") / fname, "r", encoding="utf-8"):
            forbidden.add(fp(json.loads(line)["text"]))

    ood_300 = collect_ood_300(forbidden, per_class=100)
    print(f"Collected {len(ood_300)} OOD reviews across {dict(Counter(r['category'] for r in ood_300))}", flush=True)

    # 3. Sentiment OOD 300 Eval + Throughput
    lbl2id = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
    id2lbl = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
    texts_300 = [r["text"] for r in ood_300]
    yt_300 = [r["label"] for r in ood_300]

    t0 = time.perf_counter()
    s_res = tf_engine.predict_batch(texts_300)
    s_elapsed = time.perf_counter() - t0
    yp_300 = [lbl2id[r["sentiment"]] for r in s_res]
    s_per_cls = f1_score(yt_300, yp_300, average=None, labels=[0, 1, 2])
    s_errors = []
    for row, r, yt, yp in zip(ood_300, s_res, yt_300, yp_300):
        if yt != yp and len(s_errors) < 10:
            s_errors.append({"category": row["category"], "actual": id2lbl[yt], "pred": id2lbl[yp], "conf": r["confidence"], "text": row["text"][:180]})

    sent_metrics = {
        "n": len(ood_300),
        "accuracy": round(float(accuracy_score(yt_300, yp_300)), 4),
        "macro_f1": round(float(f1_score(yt_300, yp_300, average="macro")), 4),
        "per_class_f1": {id2lbl[i]: round(float(s_per_cls[i]), 4) for i in range(3)},
        "confusion_matrix": confusion_matrix(yt_300, yp_300, labels=[0, 1, 2]).tolist(),
        "batch_throughput_docs_per_sec": round(len(ood_300) / max(s_elapsed, 1e-6), 2),
        "sample_errors": s_errors,
    }
    print("Sentiment OOD 300:", {k: v for k, v in sent_metrics.items() if k != "sample_errors"}, flush=True)

    # 4. ABSA Full MAMS Test (500 sentences / 1,336 aspects)
    loader = ABSADatasetLoader("data/mams")
    mams_test = loader.parse_xml(os.path.join("data/mams", "test.xml"))
    tp = fp_c = fn = 0
    alsc_t, alsc_p = [], []
    t0 = time.perf_counter()
    for s in mams_test:
        spans = absa_service._extract_aspect_spans(s.text)
        pt = {t.lower() for t, _, _ in spans}
        gt = {a.term.lower() for a in s.aspects}
        tp += len(pt & gt)
        fp_c += len(pt - gt)
        fn += len(gt - pt)
        for a in s.aspects:
            pol, _, _ = absa_service._classify_aspect_sentiment(a.term, s.text)
            alsc_t.append(POLARITY_TO_ID[a.polarity])
            alsc_p.append(POLARITY_TO_ID[pol.lower()])
    absa_elapsed = time.perf_counter() - t0
    ap = round(tp / max(tp + fp_c, 1), 4)
    ar = round(tp / max(tp + fn, 1), 4)
    af1 = round(2 * ap * ar / max(ap + ar, 1e-9), 4)
    absa_metrics = {
        "mams_sentences": len(mams_test),
        "mams_aspects": len(alsc_t),
        "ate": {"precision": ap, "recall": ar, "f1": af1},
        "alsc": {
            "accuracy": round(float(accuracy_score(alsc_t, alsc_p)), 4),
            "macro_f1": round(float(f1_score(alsc_t, alsc_p, average="macro")), 4),
            "confusion_matrix": confusion_matrix(alsc_t, alsc_p, labels=[0, 1, 2]).tolist(),
        },
        "elapsed_s": round(absa_elapsed, 2),
    }
    print("ABSA Full MAMS:", absa_metrics, flush=True)

    # 5. Emotion Full GoEmotions Test (5,427)
    ds_emo = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
    emo_texts = [ex["text"] for ex in ds_emo]
    emo_y = np.zeros((len(ds_emo), 28), dtype=np.int32)
    for i, ex in enumerate(ds_emo):
        for l in ex["labels"]:
            emo_y[i, int(l)] = 1
    probs_list = []
    t0 = time.perf_counter()
    for i in range(0, len(emo_texts), 64):
        enc = emotion_service.tokenizer(emo_texts[i : i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(emotion_service.device)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(emotion_service.device.type == "cuda")):
                logits = emotion_service.model(**enc).logits.float()
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
    emo_elapsed = time.perf_counter() - t0
    emo_p = np.concatenate(probs_list, axis=0)
    th_vec = np.array([float(emotion_service.thresholds.get(l, 0.3)) for l in GO_EMOTIONS_LABELS], dtype=np.float32)
    emo_pred = (emo_p >= th_vec[None, :]).astype(np.int32)
    emo_metrics = {
        "n": len(emo_texts),
        "micro_f1": round(float(f1_score(emo_y, emo_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(emo_y, emo_pred, average="macro", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(emo_y, emo_pred)), 4),
        "mean_brier": round(float(np.mean([brier_score_loss(emo_y[:, j], emo_p[:, j]) for j in range(28)])), 4),
        "throughput_docs_per_sec": round(len(emo_texts) / max(emo_elapsed, 1e-6), 2),
    }
    print("Emotion Full Test:", emo_metrics, flush=True)

    # 6. Topic Discovery on 300 OOD reviews
    t0 = time.perf_counter()
    emb = topic_svc.encode_texts(texts_300, batch_size=32)
    red = topic_svc._reduce_dimensions(emb, n_components=5, random_state=42)
    labels = topic_svc._cluster_embeddings(red, min_cluster_size=3)
    kw_map = topic_svc._extract_c_tf_idf(texts_300, labels, top_k=5)
    t_elapsed = time.perf_counter() - t0
    clusters = sorted(set(labels) - {-1})
    non_out = labels != -1
    sil = round(float(silhouette_score(red[non_out], labels[non_out])), 4) if len(clusters) >= 2 and np.sum(non_out) > len(clusters) else 0.0
    all_kw = [w["word"].lower() for c in clusters for w in kw_map.get(c, [])[:5]]
    topic_metrics = {
        "n": len(texts_300),
        "num_clusters": len(clusters),
        "outlier_ratio": round(float(np.mean(labels == -1)), 4),
        "silhouette": sil,
        "html_artifacts_found": [w for w in all_kw if w in {"br", "lt", "gt", "amp"}],
        "throughput_docs_per_sec": round(len(texts_300) / max(t_elapsed, 1e-6), 2),
        "cluster_keywords": {str(c): [w["word"] for w in kw_map.get(c, [])[:5]] for c in clusters[:8]},
    }
    print("Topics OOD 300:", topic_metrics, flush=True)

    out = {
        "cold_load_and_memory": cold_load,
        "loaded_checkpoints": loaded_check,
        "ood_corpus": {"n": len(ood_300), "categories": dict(Counter(r["category"] for r in ood_300)), "leakage": 0},
        "sentiment_ood_300": sent_metrics,
        "absa_full_mams": absa_metrics,
        "emotion_full_test": emo_metrics,
        "topics_ood_300": topic_metrics,
    }
    (OUT_DIR / "phase5_validation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_DIR / 'phase5_validation_results.json'}")


if __name__ == "__main__":
    main()
