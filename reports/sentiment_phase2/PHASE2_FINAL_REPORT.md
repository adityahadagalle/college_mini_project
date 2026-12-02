# SentimentAI — Phase 2 Final Technical Report

**Selected Production Model:** `models/sentiment_roberta_v3_amazon_sst` (`roberta-base`, `roberta-base-amazon-sst5-v3`, `v3.0.0`)  
**Rollback Fallback Preserved:** `models/sentiment_distilbert_v2_amazon_sst` (`distilbert-base-uncased-amazon-sst5-v2`, `v2.0.0`)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)

---

## 1. Phase 1 Audit & Resolution of the 10,214 vs. 10,212 Discrepancy

Independent evaluation of `models/sentiment_distilbert_v2_amazon_sst` (`T = 1.4522`) reproduced the reported Phase 1 metrics exactly:
- **Combined Test (`N = 3,232`)**: Accuracy `0.7438`, Macro F1 `0.7165`, Weighted F1 `0.7470`, Negative F1 `0.7796`, Neutral F1 `0.5275`, Positive F1 `0.8424`.
- **Amazon Test (`N = 1,022`)**: Accuracy `0.7896`, Macro F1 `0.7910`, Neutral F1 `0.7167`.
- **SST-5 Test (`N = 2,210`)**: Accuracy `0.7226`, Macro F1 `0.6592`, Neutral F1 `0.3680`.

**Two-Sample Discrepancy Root Cause:** In `backend/app/datasets/amazon_sst_pipeline.py` (lines 239–243), `deduplicate_and_resolve_conflicts()` reported `10,214` remaining Amazon records *before* cross-source leakage filtering (`amazon_clean = [r for r in amazon_clean if r["fp"] not in all_sst_fps]`). Exactly **2** Amazon records matched SST-5 normalized fingerprints and were dropped, leaving **10,212** records split 80/10/10 into `train` (8,169), `val` (1,021), and `test` (1,022).

---

## 2. Phase 2 Deep Error Analysis Summary

Full details are in [PHASE2_ERROR_ANALYSIS.md](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/reports/sentiment_phase2/PHASE2_ERROR_ANALYSIS.md). Key findings across `828` Combined Test errors:
- **88.0% of all errors (729 / 828)** involve the `NEUTRAL` boundary (`NEG->NEU`: 253, `NEU->NEG`: 180, `POS->NEU`: 153, `NEU->POS`: 143).
- **SST-5 Neutral (`F1 = 0.3680`) vs. Amazon Neutral (`F1 = 0.7167`)**: SST-5 label 2 contains literary, hedged, and sarcastic movie critic fragments (19.0% of SST-5 train), whereas global inverse-frequency class weights over-predicted `NEUTRAL` on SST-5 `NEG`/`POS` (precision `0.3438`).
- **Truncation (`max_length = 256`)**: 3.02% of train, 3.21% of val, and 1.89% of test exceed 256 tokens, causing late-review sentiment reversals in Amazon reviews to be truncated.

---

## 3. Phase 3 Dataset Preparation (`data/processed_sentiment_v2/`)

Implemented in [amazon_sst_phase2_pipeline.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/datasets/amazon_sst_phase2_pipeline.py):
- **Held-out splits preserved verbatim** from Phase 1 (`val.jsonl` N=2,121, `test.jsonl` N=3,232, `test_amazon.jsonl` N=1,022, `test_sst.jsonl` N=2,210) — zero test modifications, zero synthetic labels.
- **Training expansion**: Streamed `73,278` Amazon Reviews 2023 records, skipped `5,640` overlapping with `v1` and `259` short records, and added `3,000` real-rating reviews (`750` 2-star, `1,500` 3-star, `750` 4-star).
- **Final `v2` Training Set (`N = 19,698`)**: `POSITIVE = 7,073`, `NEGATIVE = 6,780`, `NEUTRAL = 5,845` (`SST-5 = 8,529`, `Amazon = 11,169`).
- **Fingerprint Leakage Verification**: `train_val = 0`, `train_test = 0`, `val_test = 0`.

---

## 4. Phase 4 & 5 Training Experiments & Architecture Comparison (Validation Split, `N = 2,121`)

All candidates were selected strictly by **Validation Macro F1** using [phase2_experiments.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/training/phase2_experiments.py):

| Experiment | Model | Dataset | Config Summary | Best Ep | Val Acc | Val Macro F1 | NEG F1 | NEU F1 | POS F1 | SST-5 Val F1 | Amazon Val F1 | Time (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp1_lr2e5_ls005` (Phase 1 Ref) | `distilbert-base-uncased` | `v1` | CE, inv weights, `lr=2e-5`, `ls=0.05`, `len=256` | 4 | 0.7393 | 0.7254 | 0.7576 | 0.5805 | 0.8382 | — | — | 558.5 |
| `p2_distilbert_src_bal` | `distilbert-base-uncased` | `v2` | 50/50 source-balanced, CE, `lr=2e-5`, `ls=0.05` | 4 | 0.7355 | 0.7188 | 0.7618 | 0.5552 | 0.8395 | 0.6383 | 0.7790 | 853.8 |
| `p2_distilbert_focal` | `distilbert-base-uncased` | `v2` | 50/50 source-balanced, Focal (`gamma=1.5`), `ls=0.0` | 2 | 0.7421 | 0.7163 | 0.7838 | 0.5293 | 0.8357 | 0.6491 | 0.7687 | 1359.7 |
| **`p2_roberta_base`** | **`roberta-base`** | `v2` | 50/50 source-balanced, CE, `lr=2e-5`, `ls=0.05`, `bs=8x4`, `len=192` | **3** | **0.7718** | **0.7521** | **0.8011** | **0.5931** | **0.8622** | **0.6814** | **0.7959** | 1082.3 |
| `p2_deberta_v3_small` | `microsoft/deberta-v3-small` | `v2` | `use_bf16=True`, `bs=8x4`, `len=192` | — | — | FAILED | — | — | — | — | — | — |

**DeBERTa-v3-small Failure Note:** Aborted on RTX 3050 4 GB with `RuntimeError: expected scalar type Half but found Float` under mixed precision (previously also failed under FP16 scaler unscaling). Per instructions, DeBERTa was not retried.

---

## 5. Phase 7 Calibration Results (Validation-Fitted Temperature Scaling)

| Model | Fitted `T` | Val ECE (Before -> After) | Val Brier (Before -> After) | Val NLL (Before -> After) | Combined Test ECE (Before -> After) | Combined Test Brier | Combined Test NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `phase1_distilbert_ref` | 1.4522 | 0.1068 -> 0.0299 | 0.3919 -> 0.3719 | 0.6905 -> 0.6449 | 0.0915 -> 0.0513 | 0.3552 | 0.6251 |
| **`p2_roberta_base`** | **1.3242** | **0.0795 -> 0.0340** | **0.3396 -> 0.3280** | **0.5985 -> 0.5732** | **0.0640 -> 0.0362** | **0.3079** | **0.5404** |

`p2_roberta_base` Combined Test confidence-bucket accuracy (calibrated, `T = 1.3242`):
- `[0.00, 0.50)`: `42.57%` (`n=148`)
- `[0.50, 0.60)`: `49.24%` (`n=329`)
- `[0.60, 0.75)`: `64.08%` (`n=618`)
- `[0.75, 0.90)`: `84.41%` (`n=1,360`)
- `[0.90, 1.00)`: `97.30%` (`n=777`)

---

## 6. Phase 8 Held-Out Test Results (`phase2_model_comparison.json`)

| Split | Model | N | Accuracy | Macro F1 | Weighted F1 | NEG F1 | NEU F1 | POS F1 | ECE | Brier | Confusion Matrix (`[NEG, NEU, POS]`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Combined** | `phase1_distilbert_ref` | 3,232 | 0.7438 | 0.7165 | 0.7470 | 0.7796 | 0.5275 | 0.8424 | 0.0513 | 0.3552 | `[[941, 253, 59], [180, 407, 143], [40, 153, 1056]]` |
| **Combined** | **`p2_roberta_base`** | 3,232 | **0.7812** | **0.7484** | **0.7800** | **0.8126** | **0.5517** | **0.8808** | **0.0362** | **0.3079** | `[[991, 218, 44], [182, 400, 148], [13, 102, 1134]]` |
| **Amazon** | `phase1_distilbert_ref` | 1,022 | 0.7896 | 0.7910 | 0.7909 | 0.7851 | 0.7167 | 0.8713 | 0.0449 | 0.3011 | `[[263, 70, 8], [59, 253, 29], [7, 42, 291]]` |
| **Amazon** | **`p2_roberta_base`** | 1,022 | **0.8063** | **0.8073** | **0.8072** | **0.8193** | **0.7293** | **0.8732** | **0.0280** | **0.2840** | `[[272, 62, 7], [50, 256, 35], [1, 43, 296]]` |
| **SST-5** | `phase1_distilbert_ref` | 2,210 | 0.7226 | 0.6592 | 0.7278 | 0.7775 | 0.3680 | 0.8320 | 0.0588 | 0.3802 | `[[678, 183, 51], [121, 154, 114], [33, 111, 765]]` |
| **SST-5** | **`p2_roberta_base`** | 2,210 | **0.7697** | **0.6929** | **0.7655** | **0.8101** | **0.3850** | **0.8835** | **0.0458** | **0.3189** | `[[719, 156, 37], [132, 144, 113], [12, 59, 838]]` |

---

## 7. Phase 6 Hard-Example Suite (`18` Examples)

Both models scored **13 / 18 (72.22%)**, with `p2_roberta_base` fixing three critical baseline errors:
- `"The latest update noticeably improved page load speeds, cutting my daily workflow time in half."` -> `POSITIVE` (`0.8714` vs DistilBERT `NEUTRAL` `0.5388`)
- `"I expected better quality, but it works fine."` -> `NEUTRAL` (`0.7874` vs DistilBERT `POSITIVE` `0.5995`)
- `"Not bad at all, actually quite comfortable for long flights."` -> `POSITIVE` (`0.6039` vs DistilBERT `NEUTRAL` `0.7675`)

Remaining `p2_roberta_base` misses (`5/18`):
1. `"The product is cheap and affordable."` -> `NEGATIVE` (`0.4902`, `is_uncertain=True`)
2. `"The product is cheap, but the quality is excellent."` -> `NEUTRAL` (`0.5242`, `is_uncertain=True`)
3. `"Oh great, another cracked screen right out of the box—just what I needed."` -> `NEUTRAL` (`0.6062`, sarcasm)
4. `"Compared to the previous generation, this model has slightly better grip and the same battery life."` -> `POSITIVE` (`0.6245`, mild comparative)
5. `"I have been using this desk lamp for a month and it does what it says on the label."` -> `POSITIVE` (`0.9091`, conversational endorsement)

---

## 8. Phase 10 Production Integration, Benchmarks & Verification

### Production Configuration
- **Checkpoint Directory**: `models/sentiment_roberta_v3_amazon_sst/` (includes `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `calibration_config.json`, `training_summary.json`, `val_logits.npz`).
- **Loader**: [tf_inference.py](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/backend/app/services/tf_inference.py) loads `models/sentiment_roberta_v3_amazon_sst` once at startup via singleton `tf_engine`, applies `T = 1.3242` and `uncertainty_threshold = 0.60`, and falls back to `models/sentiment_distilbert_v2_amazon_sst` if the RoBERTa directory is absent.
- **Unchanged Engines**: DeBERTa-v3 ABSA, RoBERTa GoEmotions, and MiniLM Topic Discovery were not modified.

### Performance & Memory Benchmarks (`roberta-base-amazon-sst5-v3`)
- **Checkpoint Size**: `478.96 MB` (vs. `256.15 MB` DistilBERT)
- **Model Load Time**: `0.95 s`
- **Process RAM**: `1,293.9 MB` | **GPU VRAM Allocated**: `962.2 MB` (RTX 3050 4 GB)
- **GPU Latency**: `2.33 ms/sample` (batch=32), `224.38 ms` single-request with Leave-One-Out saliency
- **CPU Fallback Latency**: `9.65 ms/sample` (batch=32), `157.80 ms` single-request

### Automated Tests (`backend\.venv\Scripts\python.exe -m pytest`)
- **Run 1 (`57 passed` in `27.36s`)**: `test_retrained_sentiment_integration.py`, `test_absa.py`, `test_emotion.py`, `test_topics.py`, `test_prediction_and_core.py`.
- **Run 2 (`24 passed` in `39.44s`)**: `test_api_routes.py`, `test_dataset_pipeline.py`, `test_inference_engine.py`, `test_zero_shot_generalization.py`.

### Live FastAPI Verification (`uvicorn app.main:app --port 8010`)
- `/api/v1/health` -> `200 OK`, `model_loaded: true`
- `/api/v1/predict` core cases:
  - Positive (`"This product exceeded all my expectations..."`) -> `POSITIVE` (`0.9163`, `185.61ms` first call)
  - Negative (`"Absolutely terrible experience..."`) -> `NEGATIVE` (`0.8998`, `50.24ms`)
  - Neutral (`"It is an average product..."`) -> `NEUTRAL` (`0.8861`, `42.11ms`)
  - Negation (`"The product is not good at all..."`) -> `NEGATIVE` (`0.8992`, `41.43ms`)
  - Mixed (`"The battery life is great, however..."`) -> `NEUTRAL` (`0.6945`, `54.22ms`)
  - Long review (80x repeated sentence) -> `POSITIVE` (`0.6800`, `97.11ms`)
  - Ambiguous (`"It is fine I guess, maybe a bit pricey..."`) -> `NEUTRAL` (`0.8277`, `77.36ms`)
- `/api/v1/predict` on all 18 hard examples -> `13 / 18` (exact parity with offline calibrated evaluation).
- Frontend schema compatibility verified in `frontend/src/components/intelligence/ReviewIntelligence.tsx` (`probabilities.positive/neutral/negative` and uppercase keys both supported).

---

## 9. Known Limitations & Rollback Instructions

### Known Limitations
1. `p2_roberta_base` was trained with `max_length = 192` to fit within 4 GB VRAM alongside `batch_size = 8`; very long reviews (>192 tokens) are truncated.
2. Lexical bias on `"cheap"` (`"cheap and affordable"` -> `NEGATIVE`, `is_uncertain=True`) and subtle sarcasm (`"Oh great, another cracked screen..."` -> `NEUTRAL`) remain challenging.
3. SST-5 Neutral F1 (`0.3850`) remains bounded by intrinsic annotator subjectivity in movie-critic fragments.

### Rollback Instructions
To roll back immediately to the previous DistilBERT checkpoint (`models/sentiment_distilbert_v2_amazon_sst`):
1. Rename or move `models/sentiment_roberta_v3_amazon_sst` (or change `DEFAULT_CHECKPOINT_DIR` in `backend/app/services/tf_inference.py` to `"models/sentiment_distilbert_v2_amazon_sst"`).
2. Restart the FastAPI server; `TFInferenceEngine` automatically falls back to `models/sentiment_distilbert_v2_amazon_sst` (`v2.0.0`, `T = 1.4522`).
