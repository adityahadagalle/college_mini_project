"""Phase 3: Improved Dataset Pipeline (v2) preserving exact Phase 1 val/test splits.

- Keeps official SST-5 val/test and Phase 1 Amazon val/test 100% unchanged for fair comparison.
- Expands training set with additional verified Amazon Reviews 2023 across more categories
  (including Electronics and Home_and_Kitchen) with strict fingerprint leakage prevention
  against val and test.
- Records full provenance and dataset audit.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from app.datasets.amazon_sst_pipeline import (
    ID2LABEL,
    deduplicate_and_resolve_conflicts,
    fingerprint_text,
    make_preprocessor,
    map_amazon_rating,
    save_jsonl,
)

V1_DIR = Path("data/processed_sentiment")
V2_DIR = Path("data/processed_sentiment_v2")

EXTRA_AMAZON_CATEGORIES = [
    ("Electronics", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Electronics.jsonl"),
    ("Home_and_Kitchen", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Home_and_Kitchen.jsonl"),
    ("Software", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Software.jsonl"),
    ("All_Beauty", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl"),
    ("Digital_Music", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Digital_Music.jsonl"),
    ("Appliances", "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Appliances.jsonl"),
]

# Target ~2,700 NEW Amazon train samples per class on top of existing ~2,720 -> ~5,400 per class
NEW_PER_CLASS_TARGET = 2700


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    pre = make_preprocessor()

    # 1. Copy exact val and test splits from V1 for apples-to-apples Phase 8 evaluation
    for fname in ("val.jsonl", "test.jsonl", "test_amazon.jsonl", "test_sst.jsonl"):
        shutil.copy2(V1_DIR / fname, V2_DIR / fname)

    v1_train = load_jsonl(V1_DIR / "train.jsonl")
    v1_val = load_jsonl(V1_DIR / "val.jsonl")
    v1_test = load_jsonl(V1_DIR / "test.jsonl")

    forbidden_fps = {fingerprint_text(r["text"]) for r in v1_val + v1_test}
    existing_train_fps = {fingerprint_text(r["text"]) for r in v1_train}

    # 2. Stream additional diverse Amazon Reviews 2023 (real ratings 1-5)
    per_cat_cap = NEW_PER_CLASS_TARGET // len(EXTRA_AMAZON_CATEGORIES) + 150
    collected: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    raw_scanned = 0

    for cat_name, url in EXTRA_AMAZON_CATEGORIES:
        cat_counts = {0: 0, 1: 0, 2: 0}
        ds = load_dataset("json", data_files=url, split="train", streaming=True)
        for ex in ds:
            raw_scanned += 1
            if all(cat_counts[c] >= per_cat_cap for c in (0, 1, 2)):
                break
            label = map_amazon_rating(ex.get("rating"))
            if label is None or cat_counts[label] >= per_cat_cap:
                continue

            title = (ex.get("title") or "").strip()
            body = (ex.get("text") or "").strip()
            combined = f"{title}. {body}" if (title and body and title.lower() not in body.lower()) else (body or title)
            if not combined or len(combined) < 5:
                continue
            cleaned = pre.clean_text(combined)
            if len(cleaned) < 5:
                continue

            fp = fingerprint_text(cleaned)
            if fp in forbidden_fps or fp in existing_train_fps:
                continue

            collected[label].append(
                {
                    "text": cleaned,
                    "label": label,
                    "label_name": ID2LABEL[label],
                    "source": f"amazon_2023_{cat_name}_v2",
                    "raw_label": float(ex["rating"]),
                    "fp": fp,
                }
            )
            existing_train_fps.add(fp)
            cat_counts[label] += 1

    extra_rows: List[Dict[str, Any]] = []
    for c in (0, 1, 2):
        extra_rows.extend(collected[c][:NEW_PER_CLASS_TARGET])

    extra_clean, extra_dedup = deduplicate_and_resolve_conflicts(extra_rows)
    v2_train = v1_train + [{k: v for k, v in r.items() if k != "fp"} for r in extra_clean]

    # Final leakage verification
    tr_fps = {fingerprint_text(r["text"]) for r in v2_train}
    va_fps = {fingerprint_text(r["text"]) for r in v1_val}
    te_fps = {fingerprint_text(r["text"]) for r in v1_test}
    assert len(tr_fps & va_fps) == 0, "Train/Val leakage detected!"
    assert len(tr_fps & te_fps) == 0, "Train/Test leakage detected!"

    save_jsonl(V2_DIR / "train.jsonl", v2_train)

    audit = {
        "v1_train_size": len(v1_train),
        "extra_amazon_raw_scanned": raw_scanned,
        "extra_amazon_dedup": extra_dedup,
        "v2_train_size": len(v2_train),
        "v2_train_class_dist": dict(Counter(r["label_name"] for r in v2_train)),
        "v2_train_source_dist": dict(Counter("sst5" if r["source"] == "sst5" else "amazon_2023" for r in v2_train)),
        "val_size": len(v1_val),
        "test_size": len(v1_test),
        "leakage_overlap": {"train_val": len(tr_fps & va_fps), "train_test": len(tr_fps & te_fps)},
    }
    with open(V2_DIR / "dataset_audit_v2.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print("Phase 3 V2 dataset complete!")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
