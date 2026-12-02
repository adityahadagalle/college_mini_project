"""Phase 2 dataset curation pipeline for Amazon Reviews 2023 + SST-5.

Preserves exact Phase 1 validation and held-out test splits (val.jsonl, test.jsonl,
test_amazon.jsonl, test_sst.jsonl) for strictly fair evaluation, while expanding the
training set with additional deduplicated, leakage-checked Amazon 2023 2-star, 3-star,
and 4-star reviews (no synthetic labels).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset


def _load_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load config & preprocessor directly without triggering app.datasets.__init__ (TensorFlow)
import types
_backend_dir = Path(__file__).resolve().parents[2]
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))
if "app" not in sys.modules:
    _app_pkg = types.ModuleType("app")
    _app_pkg.__path__ = [str(_backend_dir / "app")]
    sys.modules["app"] = _app_pkg
if "app.datasets" not in sys.modules:
    _ds_pkg = types.ModuleType("app.datasets")
    _ds_pkg.__path__ = [str(_backend_dir / "app" / "datasets")]
    sys.modules["app.datasets"] = _ds_pkg
sys.modules["app.datasets.config"] = _load_module("app.datasets.config", "config.py")
sys.modules["app.datasets.preprocessor"] = _load_module("app.datasets.preprocessor", "preprocessor.py")
_v1_pipe = _load_module("app.datasets.amazon_sst_pipeline", "amazon_sst_pipeline.py")

AMAZON_CATEGORIES = _v1_pipe.AMAZON_CATEGORIES
ID2LABEL = _v1_pipe.ID2LABEL
deduplicate_and_resolve_conflicts = _v1_pipe.deduplicate_and_resolve_conflicts
fingerprint_text = _v1_pipe.fingerprint_text
make_preprocessor = _v1_pipe.make_preprocessor
map_amazon_rating = _v1_pipe.map_amazon_rating
save_jsonl = _v1_pipe.save_jsonl

V1_DIR = Path("data/processed_sentiment")
V2_DIR = Path("data/processed_sentiment_v2")

# Target additional training examples per raw star rating (2-star=NEG, 3-star=NEU, 4-star=POS)
EXTRA_TARGETS_BY_STAR = {
    2.0: 750,
    3.0: 1500,
    4.0: 750,
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stream_additional_amazon(
    pre: Any, forbidden_fps: Set[str]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream additional 2, 3, and 4-star Amazon 2023 reviews with zero overlap."""
    collected_by_star: Dict[float, List[Dict[str, Any]]] = {2.0: [], 3.0: [], 4.0: []}
    per_cat_cap = {star: (cap // len(AMAZON_CATEGORIES)) + 50 for star, cap in EXTRA_TARGETS_BY_STAR.items()}
    scanned = 0
    skipped_overlap = 0
    skipped_short = 0

    for cat_name, url in AMAZON_CATEGORIES:
        cat_counts = {2.0: 0, 3.0: 0, 4.0: 0}
        ds = load_dataset("json", data_files=url, split="train", streaming=True)
        for ex in ds:
            scanned += 1
            if all(cat_counts[s] >= per_cat_cap[s] for s in EXTRA_TARGETS_BY_STAR):
                break
            try:
                rating = float(ex.get("rating"))
            except (TypeError, ValueError):
                continue
            if rating not in EXTRA_TARGETS_BY_STAR:
                continue
            if cat_counts[rating] >= per_cat_cap[rating]:
                continue

            title = (ex.get("title") or "").strip()
            body = (ex.get("text") or "").strip()
            combined = (
                f"{title}. {body}"
                if (title and body and title.lower() not in body.lower())
                else (body or title)
            )
            cleaned = pre.clean_text(combined)
            if len(cleaned) < 15:
                skipped_short += 1
                continue

            fp = fingerprint_text(cleaned)
            if fp in forbidden_fps:
                skipped_overlap += 1
                continue

            label = map_amazon_rating(rating)
            if label is None:
                continue

            forbidden_fps.add(fp)
            collected_by_star[rating].append(
                {
                    "text": cleaned,
                    "label": label,
                    "label_name": ID2LABEL[label],
                    "source": f"amazon_2023_{cat_name}",
                    "raw_label": rating,
                    "fp": fp,
                }
            )
            cat_counts[rating] += 1

    extra_rows: List[Dict[str, Any]] = []
    for star, cap in EXTRA_TARGETS_BY_STAR.items():
        extra_rows.extend(collected_by_star[star][:cap])

    stats = {
        "raw_scanned": scanned,
        "skipped_overlap_with_v1": skipped_overlap,
        "skipped_short": skipped_short,
        "collected_before_dedup": len(extra_rows),
        "star_dist": dict(Counter(r["raw_label"] for r in extra_rows)),
    }
    return extra_rows, stats


def main() -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    pre = make_preprocessor()

    v1_train = load_jsonl(V1_DIR / "train.jsonl")
    v1_val = load_jsonl(V1_DIR / "val.jsonl")
    v1_test = load_jsonl(V1_DIR / "test.jsonl")
    v1_test_amz = load_jsonl(V1_DIR / "test_amazon.jsonl")
    v1_test_sst = load_jsonl(V1_DIR / "test_sst.jsonl")

    for r in v1_train:
        r["fp"] = fingerprint_text(r["text"])
    val_fps = {fingerprint_text(r["text"]) for r in v1_val}
    test_fps = {fingerprint_text(r["text"]) for r in v1_test}
    train_fps = {r["fp"] for r in v1_train}
    forbidden_fps = train_fps | val_fps | test_fps

    print("Streaming additional Amazon 2023 2-star, 3-star, and 4-star reviews...")
    extra_raw, extra_stats = stream_additional_amazon(pre, forbidden_fps)
    extra_clean, extra_dedup = deduplicate_and_resolve_conflicts(extra_raw)
    extra_clean = [r for r in extra_clean if r["fp"] not in val_fps and r["fp"] not in test_fps and r["fp"] not in train_fps]

    v2_train = v1_train + extra_clean

    v2_train_fps = {r["fp"] for r in v2_train}
    assert len(v2_train_fps & val_fps) == 0, "Leakage between v2_train and val!"
    assert len(v2_train_fps & test_fps) == 0, "Leakage between v2_train and test!"

    save_jsonl(V2_DIR / "train.jsonl", v2_train)
    save_jsonl(V2_DIR / "val.jsonl", v1_val)
    save_jsonl(V2_DIR / "test.jsonl", v1_test)
    save_jsonl(V2_DIR / "test_amazon.jsonl", v1_test_amz)
    save_jsonl(V2_DIR / "test_sst.jsonl", v1_test_sst)

    audit = {
        "version": "phase2_v2",
        "preserved_splits_from_v1": ["val.jsonl", "test.jsonl", "test_amazon.jsonl", "test_sst.jsonl"],
        "v1_train_size": len(v1_train),
        "extra_amazon_stream_stats": extra_stats,
        "extra_amazon_dedup": extra_dedup,
        "extra_amazon_added": len(extra_clean),
        "v2_train_size": len(v2_train),
        "v2_train_class_dist": dict(Counter(r["label_name"] for r in v2_train)),
        "v2_train_source_dist": dict(Counter(r["source"] for r in v2_train)),
        "v2_train_amazon_class_dist": dict(
            Counter(r["label_name"] for r in v2_train if r["source"].startswith("amazon"))
        ),
        "v2_train_sst5_class_dist": dict(
            Counter(r["label_name"] for r in v2_train if r["source"] == "sst5")
        ),
        "leakage_overlap_counts": {
            "train_val": len(v2_train_fps & val_fps),
            "train_test": len(v2_train_fps & test_fps),
            "val_test": len(val_fps & test_fps),
        },
    }
    with open(V2_DIR / "dataset_audit_v2.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("Phase 2 dataset v2 complete!")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    from typing import Tuple
    main()
