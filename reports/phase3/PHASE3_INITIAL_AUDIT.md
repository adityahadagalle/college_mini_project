# Phase 3 — Initial Complete Repository & Four-Engine Audit

**Audit Date:** 2026-12-02  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM, 620 MiB used at idle), Python 3.11.18 (`backend\.venv`), PyTorch CUDA enabled.  
**Deep Learning Framework:** PyTorch + Hugging Face Transformers (no TensorFlow/Keras/ONNX introduced).

---

## 1. Deployed Checkpoints & Architectures Across All Four Engines

| Engine | Deployed Path | Architecture | Params / Size | Device & Precision |
|---|---|---|---|---|
| **1. Sentiment** | `models/sentiment_roberta_v3_amazon_sst/` (fallback: `models/sentiment_distilbert_v2_amazon_sst/`) | `RobertaForSequenceClassification` (`roberta-base`, 3-class: NEG/NEU/POS) | 478.96 MB | CUDA FP16 / CPU FP32 (`T=1.3242`, `thr=0.60`) |
| **2. ABSA (ATE)** | `models/absa/ate/` (`yangheng/deberta-v3-base-end2end-absa`) | `DebertaV2ForTokenClassification` (9 BIO labels) + spaCy `en_core_web_sm` post-processing | — | CUDA FP16 / CPU FP32 |
| **2. ABSA (ALSC)** | `models/absa/alsc/` (`yangheng/deberta-v3-base-absa-v1.1`) | `DebertaV2ForSequenceClassification` (3-class: Neg/Neu/Pos cross-encoder) | — | CUDA FP16 / CPU FP32 |
| **3. Emotion** | `models/emotion/` | `RobertaForSequenceClassification` (`multi_label_classification`, 28 GoEmotions Sigmoid heads) | 498.69 MB weights | CUDA FP16 / CPU FP32 |
| **4. Topic Discovery** | `models/topics/embedding_model/` | `BertModel` (`sentence-transformers/all-MiniLM-L6-v2`, 384-d) + UMAP/SVD + HDBSCAN + c-TF-IDF | 384-d CPU | CPU (`0` GPU VRAM) |

---

## 2. Engine-by-Engine Audit & Identified Weaknesses

### Engine 1: Sentiment (`backend/app/services/tf_inference.py`)
- **Current Verified Held-Out Performance**:
  - Combined Test (`N=3,232`): Acc `0.7812`, Macro F1 `0.7484`, NEG `0.8126`, NEU `0.5517`, POS `0.8808`, ECE `0.0362`, Brier `0.3079`.
  - Amazon Test (`N=1,022`): Acc `0.8063`, Macro F1 `0.8073`, NEU `0.7293`.
  - SST-5 Test (`N=2,210`): Acc `0.7697`, Macro F1 `0.6929`, NEU `0.3850`.
- **Weaknesses**:
  1. `max_length = 192` truncates long multi-paragraph reviews.
  2. Lexical bias on `"cheap"` (`"The product is cheap and affordable"` -> `NEGATIVE`, `0.4906`, `is_uncertain=True`).
  3. Sarcasm (`"Oh great, another cracked screen..."` -> `NEUTRAL`, `0.6068`) and mild comparisons (`"slightly better grip..."` -> `POSITIVE`, `0.6246`).
  4. SST-5 Neutral subjectivity (`F1 = 0.3850`).

### Engine 2: ABSA (`backend/app/services/absa_service.py`, `backend/app/training/absa_trainer.py`)
- **Data on Disk**: `data/mams/` (`train.xml` 1.64 MB, `val.xml` 195 KB, `test.xml` 196 KB).
- **Reported Benchmark (`models/absa/absa_metadata.json`)**: Evaluated on only **100 sentences (266 aspects)** of MAMS-ATSA Test Split:
  - ATE: Precision `0.8233`, Recall `0.7180`, F1 `0.7671`.
  - ALSC: Accuracy `0.7632`, Macro F1 `0.7530`, Brier `0.3778` — **Positive recall is only `0.59`** (`25/83` positive aspects misclassified as neutral!).
- **Weaknesses**:
  1. **Arbitrary adjective-noun chunk injection**: Lines 272–273 and 310–313 of `absa_service.py` inject *any* spaCy noun chunk containing a word from `EVALUATIVE_ADJECTIVES` even when the neural ATE model did not predict an aspect.
  2. **Rigid adjective stripping**: `_clean_noun_chunk` strips adjectives in `EVALUATIVE_ADJECTIVES` (e.g., `"fast"` in `"fast charging"` or `"new"` in `"new update"`), risking loss of essential compound-aspect modifiers.
  3. **Domain bias & narrow evaluation**: MAMS is restaurant-domain only; current evaluation covers only 100 sentences and does not measure e-commerce/multi-domain product generalization.

### Engine 3: Emotion (`backend/app/services/emotion_service.py`, `backend/app/training/emotion_trainer.py`)
- **Reported Benchmark (`models/emotion/emotion_metadata.json`)**:
  - Trained for `35` configured epochs (`bs=16, lr=2e-5, FP16`), but **`best_epoch = 1`** (`val_loss = 0.0879`, `val_macro_f1 = 0.4955`, `val_micro_f1 = 0.5766`). From epoch 2–35, `val_loss` climbed monotonically (`0.0880 -> 0.1042+`) while `train_loss` dropped (`0.0697 -> 0.0172`) — severe overfitting after Epoch 1.
  - Evaluated on only **`500` test samples**, where rare labels had `0` or `1` support (`grief=0`, `relief=0`, `nervousness=1`, `pride=1`).
- **Weaknesses**:
  1. Severe overfitting after Epoch 1 due to `35`-epoch schedule and unregularized `BCEWithLogitsLoss` without `pos_weight` or asymmetric/focal multi-label handling.
  2. Only `31` hardcoded e-commerce sentences (`ECOMMERCE_EMOTION_SAMPLES`) were mixed into training.
  3. Thresholds (`DEFAULT_CALIBRATED_THRESHOLDS`) were tuned on a small subset and collapse on rare classes (`0.15` floor).
  4. Domain shift between GoEmotions (Reddit) and product reviews (distinguishing `frustration/anger/annoyance/disappointment` vs `satisfaction/gratitude`).

### Engine 4: Topic Discovery (`backend/app/services/topic_service.py`, `backend/app/training/topic_evaluator.py`)
- **Reported Benchmark (`models/topics/topic_metadata.json`)**:
  - Benchmarked on only **`50` synthetic sentences** (`BENCHMARK_REVIEWS` in `topic_evaluator.py`).
  - `optimal_composite_score = 0.5561`, `silhouette_score = 0.1085`, `intra_cluster_cohesion = 0.6954`, `outlier_ratio = 0.04` (`min_cluster_size=3, min_samples=1, n_components=6, n_neighbors=8`).
- **Weaknesses**:
  1. `min_cluster_size=3, min_samples=1` is tuned for a tiny 50-doc synthetic corpus and over-fragments or misclusters real multi-category corpora (500–2,000+ reviews).
  2. UMAP vs `TruncatedSVD` fallback behavior and topic stability across unseen product categories have never been evaluated on real Amazon Reviews 2023 data.
  3. No `CentroidProjection` out-of-sample stability evaluation or topic coherence (NPMI / c-TF-IDF diversity) benchmark on real reviews.

---

## 3. FastAPI & Frontend Schema Audit
- **Backend Schemas (`backend/app/schemas/`)**:
  - `sentiment.py`: `PredictResponse` (`sentiment`, `confidence`, `is_uncertain`, `uncertainty_threshold`, `probabilities`, `latency_ms`, `explainability`).
  - `absa.py`: `ABSAResponse` (`aspects`: `aspect_term`, `polarity`, `confidence`, `probabilities`, `start_char`, `end_char`).
  - `emotion.py`: `EmotionResponse` (`detected_emotions`, `cx_breakdown`, `model_name`, `model_version`).
  - `topic.py`: `TopicListResponse`, `TopicDiscoveryJobStatus`, `TopicComparisonResponse`.
- **Frontend Compatibility**: All 4 engines are independent singletons in FastAPI and consumed by dedicated frontend views (`ReviewIntelligence.tsx`, `AspectExplorer.tsx`, `EmotionAnalytics.tsx`).
- **Test Baseline**: `81 / 81` existing tests pass (`57` core/integration + `24` routes/dataset/inference).
