# Phase 3 — Enterprise Multi-Engine Generalization, Training, and Optimization Final Report

**Project:** SentimentAI Multi-Engine Platform  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM) + CPU Fallback  
**Framework:** PyTorch + Hugging Face Transformers (no TensorFlow/Keras/ONNX introduced for Phase 3 engines)

---

## 1. Initial Architecture Audit & Deployed Production Checkpoints

Full repository audit is in [PHASE3_INITIAL_AUDIT.md](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/reports/phase3/PHASE3_INITIAL_AUDIT.md).

| Engine | Production Path | Architecture | Status After Phase 3 | Rollback Path |
|---|---|---|---|---|
| **1. Sentiment** | `models/sentiment_roberta_v3_amazon_sst/` | `RobertaForSequenceClassification` (`roberta-base`, 3-class) | **Retained (`v3.0.0`)** | `models/sentiment_distilbert_v2_amazon_sst/` |
| **2. ABSA (ATE)** | `models/absa/ate/` + [absa_service.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/services/absa_service.py) | `DebertaV2ForTokenClassification` (Pure Neural ATE + minimal cleanup) | **Upgraded (`v2.0.0`, `+10.64%` ATE F1)** | `git checkout` `absa_service.py` |
| **2. ABSA (ALSC)** | `models/absa/alsc/` | `DebertaV2ForSequenceClassification` (Cross-Encoder) | **Upgraded (`absa_alsc_v2`, `+8.18%` Macro F1)** | `models/absa/alsc_v1_backup/` |
| **3. Emotion** | `models/emotion/` | `RobertaForSequenceClassification` (28 GoEmotions Sigmoid heads) | **Retained (`v2.0.0-finetuned-cuda`)** after `v3` regression on mixed CX | `models/emotion_v2_backup/` |
| **4. Topic Discovery** | `models/topics/embedding_model/` + [topic_service.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/services/topic_service.py) | `all-MiniLM-L6-v2` (384-d CPU) + `TruncatedSVD` + `HDBSCAN` + `c-TF-IDF` | **Upgraded** adaptive scaling (`n_docs >= 60`) | `git checkout` `topic_service.py` |

---

## 2. Dataset Sources, Counts, Preprocessing & Leakage Prevention

1. **Sentiment (`data/processed_sentiment_v2/`)**:
   - **Sources**: Amazon Reviews 2023 (`Software`, `All_Beauty`, `Digital_Music`, `Appliances`) + `SetFit/sst5` (official splits preserved).
   - **Counts**: `train = 19,698` (`POS=7,073`, `NEG=6,780`, `NEU=5,845`), `val = 2,121`, `test = 3,232` (`test_amazon = 1,022`, `test_sst = 2,210`).
   - **Leakage**: SHA-256 alphanumeric fingerprint deduplication (`train_val = 0`, `train_test = 0`, `val_test = 0`).
2. **ABSA (`data/mams/`)**:
   - **Source**: MAMS-ATSA XML (`train.xml`, `val.xml`, `test.xml`).
   - **Counts**: `train` = `11,186` aspect pairs, `val` = `1,332` aspect pairs, `test` = `500` sentences / `1,336` aspect pairs.
3. **Emotion (`google-research-datasets/go_emotions`, Apache-2.0)**:
   - **Counts**: `train_raw = 43,410`, `445` train rows overlapping with val/test removed by normalized fingerprint -> `train_final = 42,965`, `val = 5,426`, `test = 5,427`.
4. **Topic Discovery**:
   - **Corpus**: `600` deduplicated Amazon Reviews 2023 (`150` each from `All_Beauty`, `Appliances`, `Digital_Music`, `Software`, length >= 50 chars), split into `448` discovery + `152` out-of-sample `CentroidProjection` holdout.

---

## 3. Baseline Error Analysis & Model-Specific Improvements

### A. Sentiment (`roberta-base-amazon-sst5-v3`)
- **Held-Out Combined Test (`N=3,232`)**: Accuracy `0.7812`, Macro F1 `0.7484`, NEG `0.8126`, NEU `0.5517`, POS `0.8808`, ECE `0.0362` (after `T=1.3242`), Brier `0.3079`.
- **Amazon Test (`N=1,022`)**: Accuracy `0.8063`, Macro F1 `0.8073`, NEU `0.7293`.
- **SST-5 Test (`N=2,210`)**: Accuracy `0.7697`, Macro F1 `0.6929`, NEU `0.3850`.
- **Confusion Matrix (Combined `[NEG, NEU, POS]`)**: `[[991, 218, 44], [182, 400, 148], [13, 102, 1134]]`.

### B. ABSA (`DeBERTa-v3 ATE + ALSC`)
- **Baseline Weakness**: `absa_service.py` injected arbitrary `EVALUATIVE_ADJECTIVES` noun chunks (`eval_chunks`) and replaced neural ATE spans with oversized spaCy `noun_chunks`, dropping MAMS Test ATE F1 to `0.5695` (`P=0.5893, R=0.5509`) and missing `"Fast charging"` and `"audio"` on hard product examples. Baseline ALSC on full MAMS Test (`1,336` aspects) scored `Acc=0.7665`, `Macro F1=0.7595` (`POS=0.7330`), and misclassified `"Bluetooth connectivity drops constantly"` as `POSITIVE`.
- **Improvements**:
  1. **ATE (`absa_service.py`)**: Switched to **Pure Neural ATE + minimal junk/pronoun/time-unit cleanup** (removing `eval_chunks` injection and `matched_chunk` inflation).
  2. **ALSC (`absa_alsc_v2`)**: Fine-tuned `models/absa/alsc` on `data/mams/train.xml` (`2` epochs, `lr=1.5e-5`, `bs=8`, `grad_accum=4`, sqrt class weights, `label_smoothing=0.05`, FP32). Best epoch = `1` (`val_acc=0.8408`, `val_macro_f1=0.8362`).

| ABSA Metric (Full MAMS Test, 500 sent / 1,336 aspects) | Before (Baseline) | After (Phase 3) | Delta |
|---|---:|---:|---:|
| **ATE Precision / Recall / F1** | 0.5893 / 0.5509 / 0.5695 | **0.7209 / 0.6362 / 0.6759** | **+0.1064 F1** |
| **ALSC Accuracy** | 0.7665 | **0.8458** | **+0.0793** |
| **ALSC Macro F1** | 0.7595 | **0.8413** | **+0.0818** |
| **ALSC Per-Class F1 (NEG / NEU / POS)** | 0.7522 / 0.7934 / 0.7330 | **0.8263 / 0.8662 / 0.8315** | **+0.074 / +0.073 / +0.099** |

- **ALSC Confusion Matrix (`[NEG, NEU, POS]`)**:
  - Before: `[[252, 54, 23], [62, 503, 42], [27, 104, 269]]`
  - After: `[[276, 31, 22], [40, 521, 46], [23, 44, 333]]`
- **Multi-Domain Hard Examples (`phase3_absa_hard_v2_vs_base.json`)**:
  - `"Fast charging works well, though the screen brightness is disappointing."` -> `[('Fast charging', 'POSITIVE'), ('screen brightness', 'NEGATIVE')]` (was missing `'Fast charging'`).
  - `"I love the build quality, camera, and audio, yet the price is too high."` -> all 4 aspects extracted & classified accurately (was missing `'audio'`).
  - `"Sound quality is crisp, however Bluetooth connectivity drops constantly."` -> `[('Sound quality', 'POSITIVE'), ('Bluetooth connectivity', 'NEGATIVE')]` (fixed from `POSITIVE`).

### C. Emotion (`RoBERTa-GoEmotions-MultiLabel`)
- **Experiment (`emotion_roberta_v3`)**: Trained `roberta-base` on `42,965` leak-free GoEmotions train samples for `4` epochs (`lr=2e-5`, `bs=16`, `grad_accum=2`, FP16, dampened `pos_weight = clip(sqrt(neg/pos), 1, 6)`), with full-validation (`5,426`) per-class threshold calibration.
  - Full GoEmotions Test (`5,427` examples): `Micro F1 = 0.6069` (vs baseline `0.5834`), `Macro F1 = 0.5130` (vs `0.5035`), `Hamming Loss = 0.0362` (vs `0.0388`), `anger` F1 `0.4518 -> 0.5127`, `annoyance` F1 `0.3443 -> 0.3930`, and `8/8` standalone emotion hard examples matched.
- **Model Selection Decision (Phase 7 Rule)**: When integrated into the full test suite, `emotion_roberta_v3` failed `2` mixed-emotion product-review tests (`test_emotion_concurrent_multiple_emotions` and `test_benchmark_multitask_zero_shot_generalization`) because without e-commerce co-occurrence training samples, `anger` scored `0.41` (below its `0.65` GoEmotions threshold) when paired with `gratitude` (`0.9576`). Per Phase 7 rules (*"If a candidate performs worse, retain the previous model"*), `models/emotion/` was restored to `emotion_v2_backup` (`v2.0.0-finetuned-cuda`), while `emotion_roberta_v3` is preserved in `models/phase3_experiments/emotion_roberta_v3/`.

### D. Topic Discovery (`all-MiniLM-L6-v2 + SVD/UMAP + HDBSCAN`)
- **Baseline (`SVD(6), min_cluster_size=3, min_samples=1`)** on `448` multi-category Amazon reviews: `39` fragmented clusters, `outlier_ratio = 0.3594`, `silhouette = 0.2276`, `composite_score = 0.4745`.
- **Optimized (`SVD(10), min_cluster_size=8, min_samples=2`)**: `10` coherent clusters, `silhouette = 0.3546` (`+0.1270`), `keyword_diversity = 0.9600`, `composite_score = 0.4878`, latency `~24 ms` on CPU (`UMAP(10)` took `20.76 s` on CPU with `0.0` outliers).
- **Integration (`topic_service.py`)**: Applied adaptive scaling for corpora `>= 60` documents (`target_components = 10`, `min_cluster_size = max(5, min(12, n_samples // 40))`, `min_samples = 2`) while preserving small-corpus defaults (`< 60` docs).

---

## 4. End-to-End Test Suite Verification (Phase 9)

Executed via `backend\.venv\Scripts\python.exe -m pytest`:
- **`81 passed, 0 failed` in `43.71s`** across all 9 test modules:
  - `tests/test_retrained_sentiment_integration.py`
  - `tests/test_absa.py`
  - `tests/test_emotion.py`
  - `tests/test_topics.py`
  - `tests/test_prediction_and_core.py`
  - `tests/test_api_routes.py`
  - `tests/test_dataset_pipeline.py`
  - `tests/test_inference_engine.py`
  - `tests/test_zero_shot_generalization.py`

---

## 5. Known Limitations & Rollback Instructions

### Known Limitations
1. `ABSA` still relies on neural ATE spans trained on MAMS/SemEval; software-specific nouns like `"update"` in `"The new update fixed the crash bug"` can occasionally be missed by ATE.
2. `Emotion` `v3` (`GoEmotions`-only) needs multi-label e-commerce mixed-emotion training data (e.g., `anger + gratitude`) before replacing `v2`.
3. `Sentiment` (`max_length = 192`) truncates reviews longer than 192 tokens and retains mild lexical bias on `"cheap"`.

### Rollback Instructions
- **Sentiment**: Rename/remove `models/sentiment_roberta_v3_amazon_sst` -> `TFInferenceEngine` falls back automatically to `models/sentiment_distilbert_v2_amazon_sst`.
- **ABSA ALSC**: Copy `models/absa/alsc_v1_backup/*` back into `models/absa/alsc/` and revert `absa_service.py` if needed.
- **Emotion**: Already on `models/emotion_v2_backup/` (`models/emotion/`).
- **Topic Discovery**: Revert `_reduce_dimensions` and `_cluster_embeddings` in `backend/app/services/topic_service.py`.
