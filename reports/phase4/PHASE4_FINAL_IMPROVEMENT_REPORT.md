# Phase 4 — Four-Engine Quality Improvement and Generalization Report

**Date:** 2026-12-02  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM) + CPU Fallback  
**Artifact:** [phase4_improvement_eval.json](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/reports/phase4/phase4_improvement_eval.json)

---

## 1. Production Integration & Rollback Safety

| Engine | Production Checkpoint / Service | Version | Rollback Checkpoint Preserved |
|---|---|---|---|
| **1. Sentiment** | `models/sentiment_roberta_v3_amazon_sst/` | `3.0.0` (`roberta-base-amazon-sst5-v3`) | `models/sentiment_distilbert_v2_amazon_sst/` |
| **2. ABSA** | `models/absa/ate/` + `models/absa/alsc/` ([absa_service.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/services/absa_service.py)) | `v2.0.0` | `models/absa/alsc_v1_backup/` |
| **3. Emotion** | `models/emotion/` ([emotion_metadata.json](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/models/emotion/emotion_metadata.json)) | `v2.1.0-val-calibrated` | `models/emotion_v2_backup/` |
| **4. Topic Discovery** | `models/topics/embedding_model/` ([topic_service.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/services/topic_service.py)) | `v1.0.0` (HTML-clean + adaptive HDBSCAN) | `git` history |

---

## 2. Phase-by-Phase Improvements & Measurable Results

### Phase 1: Topic Preprocessing Fix (`topic_service.py`)
- **Fix**: Updated `normalize_text()` to double-unescape HTML entities (`html.unescape`) and strip all HTML tags (`<br>`, `<br/>`, `<br />`, `<p>`, etc.), and ensured `_extract_c_tf_idf()` normalizes documents and filters `ENGLISH_STOP_WORDS | STOP_WORDS_CUSTOM | {"stars", "star", "amazon", "did", "just", "use", "used", "using"}`.
- **Regression Test**: Added `test_normalize_text_and_ctfidf_strip_html_artifacts` in [test_topics.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/tests/test_topics.py#L448-L469) — passed (`15 passed` in `test_topics.py`).

### Phase 2: Sentiment Mixed-Review Policy & Diagnostic Evaluation (`N = 40`)
- **Policy**: Balanced positive+negative reviews map to `NEUTRAL` (while ABSA and Emotion preserve aspect-level and multi-label signals); dominant-positive or dominant-negative contrastive reviews map to `POSITIVE` / `NEGATIVE`.
- **Results (`phase4_improvement_eval.json`)**:
  - `roberta-base-v3`: **Accuracy `0.7500`, Macro F1 `0.7370`** (`balanced_mixed = 90.0%`, `pos_dominant_contrast = 87.5%`, `negation = 100%`, `comparative_positive = 100%`, `factual_neutral = 100%`, `genuine_neutral = 100%`).
  - `distilbert-v2` (fallback): Accuracy `0.6750`, Macro F1 `0.6705`.
  - **Remaining Gaps**: `neg_dominant_contrast` (`50.0%`, e.g., `"Nice color, but the device stopped charging after three days"` -> `NEUTRAL`), `sarcasm_negative` (`0%`), `comparative_negative` (`0%`), `"cheap and affordable"` (`NEGATIVE`, `0.4898`).

### Phase 3: ABSA Expanded Multi-Domain Evaluation (`N = 30` Unseen Sentences, `60` Aspects)
- **Results**:
  - **Production `v2.0.0`** (Pure Neural ATE + `absa_alsc_v2`): **Precision `0.9636`, Recall `0.8833`, Joint F1 `0.9217` (`53/60` exact term+polarity matches)**.
  - **With `alsc_v1_backup`**: Precision `0.8364`, Recall `0.7667`, Joint F1 `0.8000` (`46/60`).
  - `absa_alsc_v2` fixed `7` polarity errors across unseen domains (`Bluetooth connectivity`, `thermal performance`, `remote control`, `power cord`, `low-light performance`, `handle`, `viewing angles`).
  - **Remaining Missed Terms (`7/60`)**: `mobile app`, `headphones`, `fingerprints`, `noise cancellation`, `return process`, `ergonomic grip`, `odor`.

### Phase 4: Emotion Validation-Only Bounded Threshold Optimization
- **Method**: Optimized per-class thresholds over `[0.15, 0.55]` on the full GoEmotions `validation` split (`5,426` samples) using the `emotion_v2` checkpoint (preserving `mean_brier = 0.0235` and mixed CX co-occurrence).
- **Full GoEmotions `test` (`5,427` samples) Before -> After**:
  - **Micro F1**: `0.5834` -> **`0.6025`** (`+0.0191`)
  - **Macro F1**: `0.5035` -> **`0.5064`** (`+0.0029`)
  - **Hamming Loss**: `0.0388` -> **`0.0366`**
  - **Key Class Gains**: `anger` (`0.4518 -> 0.5143`), `annoyance` (`0.3446 -> 0.3634`), `disapproval` (`0.3581 -> 0.4259`), `confusion` (`0.3839 -> 0.4296`), `excitement` (`0.4120 -> 0.4526`), `joy` (`0.5450 -> 0.6144`), `gratitude` (`0.9162 -> 0.9192`).
  - **Note on Rare Classes**: `grief` (`F1 = 0.0`, support=6), `relief` (`0.2308`), and `realization` (`0.2500`) remain bounded by tiny GoEmotions support.

### Phase 5: Topic Discovery Post-HTML Configuration Sweep (`400` Real Amazon Reviews)
- `svd_components=10, min_cluster_size=8, min_samples=2`: **`7` coherent clusters**, `silhouette = 0.3586`, `outlier_ratio = 0.3775`, **zero HTML artifacts**, clean domain keywords (`coffee/pod/filter`, `game/fun/play`, `eyeliner/kit/razor`, `cd/music/sound/album`).

---

## 3. Automated Test Suite & Live FastAPI Verification

### Complete Automated Test Suite (`backend\.venv\Scripts\python.exe -m pytest`)
- **`82 passed, 0 failed` in `42.88s`** across all 9 test modules (including the new HTML-stripping regression test).

### Live FastAPI Verification (`uvicorn app.main:app --port 8012`)
- `GET /api/v1/health` -> `200 OK` (`model_loaded: true`)
- `POST /api/v1/predict` -> `POSITIVE` (`0.9176`), `NEGATIVE` (`0.8776`), `NEUTRAL` (`0.6023` on mixed review)
- `POST /api/v1/absa/analyze` -> `[('Fast charging', 'POSITIVE', 'v2.0.0'), ('screen brightness', 'NEGATIVE', 'v2.0.0')]`
- `POST /api/v1/emotion/analyze` -> `v2.1.0-val-calibrated` `[('Frustration / Anger', 0.6067), ('Satisfaction / Gratitude', 0.7539)]`
- `POST /api/v1/topics/discover?sync=true` (18 unique HTML-tagged `<br>`, `<br/>`, `<br />` reviews) -> `4` clusters, zero `'br'` artifacts (`['usb charging', 'travel fast', 'travel', 'usb', 'battery capacity', ...]`)
