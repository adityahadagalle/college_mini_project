"""Dataset preparation and leakage-resistant splitting for Amazon Reviews 2023 + SST-5.

Produces reproducible, deduplicated, 3-class (0=NEGATIVE, 1=NEUTRAL, 2=POSITIVE)
train/val/test splits and separate Amazon and SST-5 held-out test sets.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from datasets import load_dataset
from sklearn.model_selection import train_test_split

from app.datasets.config import DatasetConfig
from app.datasets.preprocessor import TextPreprocessor

SEED = 42
OUTPUT_DIR = Path("data/processed_sentiment")

ID2LABEL = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}

AMAZON_CATEGORIES = [
    ("Software", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Software.jsonl"),
    ("All_Beauty", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl"),
    ("Digital_Music", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Digital_Music.jsonl"),
    ("Appliances", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Appliances.jsonl"),
]

# Target per-class raw cap from Amazon Reviews 2023 across all categories (balanced)
AMAZON_PER_CLASS_CAP = 3500


def make_preprocessor() -> TextPreprocessor:
    """Create preprocessor that preserves negations, sentiment punctuation, and emojis."""
    cfg = DatasetConfig(
        lowercase=False,  # distilbert-base-uncased handles casing; keep raw casing for inspection
        normalize_unicode=True,
        remove_html_tags=True,
        remove_urls=True,
        remove_emails=True,
        handle_emojis=False,  # preserve emojis/emoticons as sentiment signals
        normalize_whitespace=True,
        preserve_sentiment_punctuation=True,
    )
    return TextPreprocessor(cfg)


def fingerprint_text(text: str) -> str:
    """Alphanumeric lowercase fingerprint for exact and near-duplicate detection."""
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def map_amazon_rating(rating: Any) -> int | None:
    """Map 1-5 star rating to 3-class sentiment: 1-2->0 (NEG), 3->1 (NEU), 4-5->2 (POS)."""
    try:
        r = float(rating)
    except (TypeError, ValueError):
        return None
    if r in (1.0, 2.0):
        return 0
    if r == 3.0:
        return 1
    if r in (4.0, 5.0):
        return 2
    return None


def map_sst5_label(label: Any) -> int | None:
    """Map SST-5 0..4 label to 3-class sentiment: 0,1->0 (NEG), 2->1 (NEU), 3,4->2 (POS)."""
    try:
        lv = int(label)
    except (TypeError, ValueError):
        return None
    if lv in (0, 1):
        return 0
    if lv == 2:
        return 1
    if lv in (3, 4):
        return 2
    return None


def load_sst5_splits(pre: TextPreprocessor) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Load SetFit/sst5 official splits and clean them."""
    ds = load_dataset("SetFit/sst5")
    stats: Dict[str, Any] = {"raw_counts": {}, "cleaned_counts": {}, "class_dist": {}}
    out: Dict[str, List[Dict[str, Any]]] = {}

    for split in ("train", "validation", "test"):
        rows = ds[split]
        stats["raw_counts"][split] = len(rows)
        cleaned_rows: List[Dict[str, Any]] = []
        for ex in rows:
            raw_text = ex.get("text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                continue
            cleaned = pre.clean_text(raw_text)
            if len(cleaned) < 3:
                continue
            label = map_sst5_label(ex.get("label"))
            if label is None:
                continue
            cleaned_rows.append(
                {
                    "text": cleaned,
                    "label": label,
                    "label_name": ID2LABEL[label],
                    "source": "sst5",
                    "raw_label": int(ex["label"]),
                    "fp": fingerprint_text(cleaned),
                }
            )
        out[split] = cleaned_rows
        stats["cleaned_counts"][split] = len(cleaned_rows)
        stats["class_dist"][split] = dict(Counter(r["label_name"] for r in cleaned_rows))

    return out, stats


def load_amazon_balanced(pre: TextPreprocessor) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream balanced 1-2, 3, and 4-5 star reviews from Amazon Reviews 2023."""
    per_class_target_per_cat = AMAZON_PER_CLASS_CAP // len(AMAZON_CATEGORIES) + 150
    collected_by_class: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    raw_scanned = 0
    invalid_skipped = 0

    for cat_name, url in AMAZON_CATEGORIES:
        cat_counts = {0: 0, 1: 0, 2: 0}
        ds = load_dataset("json", data_files=url, split="train", streaming=True)
        for ex in ds:
            raw_scanned += 1
            if all(cat_counts[c] >= per_class_target_per_cat for c in (0, 1, 2)):
                break
            label = map_amazon_rating(ex.get("rating"))
            if label is None:
                invalid_skipped += 1
                continue
            if cat_counts[label] >= per_class_target_per_cat:
                continue

            title = (ex.get("title") or "").strip()
            body = (ex.get("text") or "").strip()
            combined = f"{title}. {body}" if (title and body and title.lower() not in body.lower()) else (body or title)
            if not combined or len(combined) < 5:
                invalid_skipped += 1
                continue

            cleaned = pre.clean_text(combined)
            if len(cleaned) < 5:
                invalid_skipped += 1
                continue

            collected_by_class[label].append(
                {
                    "text": cleaned,
                    "label": label,
                    "label_name": ID2LABEL[label],
                    "source": f"amazon_2023_{cat_name}",
                    "raw_label": float(ex["rating"]),
                    "fp": fingerprint_text(cleaned),
                }
            )
            cat_counts[label] += 1

    all_amazon: List[Dict[str, Any]] = []
    for c in (0, 1, 2):
        all_amazon.extend(collected_by_class[c][:AMAZON_PER_CLASS_CAP])

    stats = {
        "raw_scanned": raw_scanned,
        "invalid_skipped": invalid_skipped,
        "collected_before_dedup": len(all_amazon),
        "class_dist_before_dedup": dict(Counter(r["label_name"] for r in all_amazon)),
    }
    return all_amazon, stats


def deduplicate_and_resolve_conflicts(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Remove near-duplicates by fingerprint and drop contradictory-label fingerprints."""
    fp_groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        fp_groups.setdefault(r["fp"], []).append(r)

    deduped: List[Dict[str, Any]] = []
    exact_or_near_dups = 0
    contradictory_dropped = 0

    for fp, grp in fp_groups.items():
        labels = {g["label"] for g in grp}
        if len(labels) > 1:
            contradictory_dropped += len(grp)
            continue
        deduped.append(grp[0])
        exact_or_near_dups += len(grp) - 1

    return deduped, {
        "duplicates_removed": exact_or_near_dups,
        "contradictory_dropped": contradictory_dropped,
        "remaining": len(deduped),
    }


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            rec = {k: v for k, v in r.items() if k != "fp"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pre = make_preprocessor()

    print("1. Loading SetFit/sst5...")
    sst_splits, sst_stats = load_sst5_splits(pre)

    # Deduplicate within each SST split and ensure zero cross-split leakage
    sst_test_clean, sst_test_dedup = deduplicate_and_resolve_conflicts(sst_splits["test"])
    test_fps = {r["fp"] for r in sst_test_clean}

    sst_val_raw = [r for r in sst_splits["validation"] if r["fp"] not in test_fps]
    sst_val_clean, sst_val_dedup = deduplicate_and_resolve_conflicts(sst_val_raw)
    val_fps = {r["fp"] for r in sst_val_clean}

    sst_train_raw = [r for r in sst_splits["train"] if r["fp"] not in test_fps and r["fp"] not in val_fps]
    sst_train_clean, sst_train_dedup = deduplicate_and_resolve_conflicts(sst_train_raw)

    print("2. Streaming Amazon Reviews 2023...")
    amazon_raw, amazon_stats = load_amazon_balanced(pre)
    amazon_clean, amazon_dedup = deduplicate_and_resolve_conflicts(amazon_raw)

    # Remove any accidental overlap with SST-5 val/test
    all_sst_fps = {r["fp"] for r in sst_train_clean + sst_val_clean + sst_test_clean}
    amazon_clean = [r for r in amazon_clean if r["fp"] not in all_sst_fps]

    # Stratified 80/10/10 split for Amazon
    amz_labels = [r["label"] for r in amazon_clean]
    amz_train, amz_temp = train_test_split(
        amazon_clean, test_size=0.20, random_state=SEED, stratify=amz_labels
    )
    amz_temp_labels = [r["label"] for r in amz_temp]
    amz_val, amz_test = train_test_split(
        amz_temp, test_size=0.50, random_state=SEED, stratify=amz_temp_labels
    )

    combined_train = sst_train_clean + amz_train
    combined_val = sst_val_clean + amz_val
    combined_test = sst_test_clean + amz_test

    # Verify zero fingerprint overlap across combined train, val, test
    tr_fp = {r["fp"] for r in combined_train}
    va_fp = {r["fp"] for r in combined_val}
    te_fp = {r["fp"] for r in combined_test}
    assert len(tr_fp & va_fp) == 0, "Leakage between train and val!"
    assert len(tr_fp & te_fp) == 0, "Leakage between train and test!"
    assert len(va_fp & te_fp) == 0, "Leakage between val and test!"

    save_jsonl(OUTPUT_DIR / "train.jsonl", combined_train)
    save_jsonl(OUTPUT_DIR / "val.jsonl", combined_val)
    save_jsonl(OUTPUT_DIR / "test.jsonl", combined_test)
    save_jsonl(OUTPUT_DIR / "test_amazon.jsonl", amz_test)
    save_jsonl(OUTPUT_DIR / "test_sst.jsonl", sst_test_clean)

    audit = {
        "sst5": {
            "stats": sst_stats,
            "dedup": {"train": sst_train_dedup, "val": sst_val_dedup, "test": sst_test_dedup},
            "final_sizes": {"train": len(sst_train_clean), "val": len(sst_val_clean), "test": len(sst_test_clean)},
        },
        "amazon_2023": {
            "stats": amazon_stats,
            "dedup": amazon_dedup,
            "final_sizes": {"train": len(amz_train), "val": len(amz_val), "test": len(amz_test)},
            "final_class_dist": {
                "train": dict(Counter(r["label_name"] for r in amz_train)),
                "val": dict(Counter(r["label_name"] for r in amz_val)),
                "test": dict(Counter(r["label_name"] for r in amz_test)),
            },
        },
        "combined": {
            "sizes": {"train": len(combined_train), "val": len(combined_val), "test": len(combined_test)},
            "class_dist": {
                "train": dict(Counter(r["label_name"] for r in combined_train)),
                "val": dict(Counter(r["label_name"] for r in combined_val)),
                "test": dict(Counter(r["label_name"] for r in combined_test)),
            },
            "leakage_overlap_counts": {
                "train_val": len(tr_fp & va_fp),
                "train_test": len(tr_fp & te_fp),
                "val_test": len(va_fp & te_fp),
            },
        },
    }
    with open(OUTPUT_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("Dataset preparation complete!")
    print(json.dumps(audit["combined"], indent=2))


if __name__ == "__main__":
    main()
