"""Phase 3 Topic Discovery: Multi-Category Corpus Audit, HDBSCAN Optimization & CentroidProjection Evaluation.

CPU-only (0 GPU VRAM). Evaluates all-MiniLM-L6-v2 + TruncatedSVD/UMAP + HDBSCAN
on a 600-review multi-category Amazon 2023 corpus (450 discovery + 150 out-of-sample projection).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path("backend").resolve()))
from app.services.topic_service import STOP_WORDS_CUSTOM, TopicDiscoveryService, normalize_text

OUT_DIR = Path("reports/phase3")


def fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def build_corpus(per_cat: int = 150) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = [json.loads(line) for line in open("data/processed_sentiment_v2/train.jsonl", "r", encoding="utf-8")]
    seen = set()
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        src = r.get("source", "")
        if not src.startswith("amazon_2023_"):
            continue
        txt = normalize_text(r["text"])
        if len(txt) < 50:
            continue
        h = fp(txt)
        if h in seen:
            continue
        seen.add(h)
        by_cat.setdefault(src, []).append({"text": txt, "category": src, "label": r["label_name"]})

    disc, holdout = [], []
    for cat in sorted(by_cat):
        items = by_cat[cat][:per_cat]
        split_idx = int(len(items) * 0.75)
        disc.extend(items[:split_idx])
        holdout.extend(items[split_idx:])
    return disc, holdout


def ctfidf_diversity(texts: List[str], labels: np.ndarray, top_n: int = 5) -> Tuple[float, Dict[int, List[str]]]:
    clusters = sorted(set(labels) - {-1})
    if not clusters:
        return 0.0, {}
    docs_per_cluster = [" ".join(texts[i] for i in range(len(texts)) if labels[i] == c) for c in clusters]
    vec = CountVectorizer(stop_words=list(STOP_WORDS_CUSTOM), max_features=2000, ngram_range=(1, 2))
    X = vec.fit_transform(docs_per_cluster).toarray().astype(np.float64)
    vocab = np.array(vec.get_feature_names_out())
    tf = X / np.maximum(X.sum(axis=1, keepdims=True), 1.0)
    df = np.sum(X > 0, axis=0)
    idf = np.log(1.0 + len(clusters) / np.maximum(df, 1.0))
    ctfidf = tf * idf[None, :]

    all_kw = []
    kw_map: Dict[int, List[str]] = {}
    for row_idx, c in enumerate(clusters):
        top_idx = np.argsort(-ctfidf[row_idx])[:top_n]
        kws = vocab[top_idx].tolist()
        kw_map[int(c)] = kws
        all_kw.extend(kws)
    diversity = len(set(all_kw)) / max(len(all_kw), 1)
    return round(float(diversity), 4), kw_map


def evaluate_config(
    emb_disc: np.ndarray,
    emb_hold: np.ndarray,
    texts_disc: List[str],
    cats_disc: List[str],
    cats_hold: List[str],
    n_components: int,
    min_cluster_size: int,
    min_samples: int,
    use_umap: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if use_umap:
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=42)
            reduced = reducer.fit_transform(emb_disc)
            red_name = f"UMAP({n_components})"
        except Exception:
            reducer = TruncatedSVD(n_components=n_components, random_state=42)
            reduced = reducer.fit_transform(emb_disc)
            red_name = f"SVD({n_components})"
    else:
        reducer = TruncatedSVD(n_components=n_components, random_state=42)
        reduced = reducer.fit_transform(emb_disc)
        red_name = f"SVD({n_components})"

    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, metric="euclidean")
    labels = clusterer.fit_predict(reduced)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    clusters = sorted(set(labels) - {-1})
    n_clusters = len(clusters)
    outlier_ratio = round(float(np.mean(labels == -1)), 4)
    non_out = labels != -1
    sil = (
        round(float(silhouette_score(reduced[non_out], labels[non_out])), 4)
        if n_clusters >= 2 and np.sum(non_out) > n_clusters
        else 0.0
    )

    # Intra-cluster cosine cohesion & centroids in 384-d L2-normalized space
    centroids = []
    cohesions = []
    purities = []
    for c in clusters:
        idx = np.where(labels == c)[0]
        c_emb = emb_disc[idx]
        centroid = c_emb.mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-9)
        centroids.append(centroid)
        cohesions.append(float(np.mean(c_emb @ centroid)))
        cat_counts = Counter(cats_disc[i] for i in idx)
        purities.append(cat_counts.most_common(1)[0][1] / len(idx))

    mean_cohesion = round(float(np.mean(cohesions)), 4) if cohesions else 0.0
    mean_purity = round(float(np.mean(purities)), 4) if purities else 0.0
    kw_div, kw_map = ctfidf_diversity(texts_disc, labels, top_n=5)

    # Out-of-sample CentroidProjection (cosine similarity >= 0.35 threshold)
    proj_assigned = 0
    proj_sims = []
    if centroids:
        c_mat = np.vstack(centroids)
        sims = emb_hold @ c_mat.T
        max_sims = np.max(sims, axis=1)
        proj_assigned = int(np.sum(max_sims >= 0.35))
        proj_sims = [float(x) for x in max_sims]

    # Composite quality score: rewards cohesion, silhouette, keyword diversity, moderate cluster count, controlled outliers
    outlier_penalty = abs(outlier_ratio - 0.15)
    composite = round(0.30 * sil + 0.35 * mean_cohesion + 0.25 * kw_div - 0.25 * outlier_penalty, 4)

    return {
        "reducer": red_name,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "num_clusters": n_clusters,
        "outlier_ratio": outlier_ratio,
        "silhouette": sil,
        "cohesion": mean_cohesion,
        "category_purity": mean_purity,
        "keyword_diversity": kw_div,
        "holdout_projection_rate": round(proj_assigned / max(len(emb_hold), 1), 4),
        "holdout_mean_sim": round(float(np.mean(proj_sims)), 4) if proj_sims else 0.0,
        "latency_ms": elapsed_ms,
        "composite_score": composite,
        "sample_keywords": {str(k): v for k, v in list(kw_map.items())[:8]},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    disc, holdout = build_corpus(per_cat=150)
    svc = TopicDiscoveryService()

    texts_disc = [d["text"] for d in disc]
    cats_disc = [d["category"] for d in disc]
    texts_hold = [d["text"] for d in holdout]
    cats_hold = [d["category"] for d in holdout]

    emb_disc = svc.encode_texts(texts_disc, batch_size=32)
    emb_hold = svc.encode_texts(texts_hold, batch_size=32)

    configs = [
        # Baseline (from topic_metadata.json)
        (6, 3, 1, False),
        # Sweeps for real multi-category corpus
        (10, 8, 2, False),
        (10, 10, 3, False),
        (10, 12, 3, False),
        (15, 8, 2, False),
        (15, 10, 3, False),
        (15, 12, 4, False),
        (10, 10, 3, True),
    ]
    results = []
    for nc, mcs, ms, umap_flag in configs:
        res = evaluate_config(emb_disc, emb_hold, texts_disc, cats_disc, cats_hold, nc, mcs, ms, use_umap=umap_flag)
        results.append(res)
        print(
            f"[{res['reducer']} mcs={mcs} ms={ms}] clusters={res['num_clusters']} out={res['outlier_ratio']} "
            f"sil={res['silhouette']} coh={res['cohesion']} div={res['keyword_diversity']} comp={res['composite_score']}",
            flush=True,
        )

    best = max([r for r in results if 4 <= r["num_clusters"] <= 20], key=lambda x: x["composite_score"], default=results[0])
    out = {
        "corpus": {"discovery_n": len(disc), "holdout_n": len(holdout), "categories": dict(Counter(cats_disc))},
        "baseline": results[0],
        "best": best,
        "all_configs": results,
    }
    (OUT_DIR / "phase3_topic_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Topic Phase 3 results -> {OUT_DIR / 'phase3_topic_results.json'}")


if __name__ == "__main__":
    main()
