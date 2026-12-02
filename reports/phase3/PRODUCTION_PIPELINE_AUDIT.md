# Production Inference Pipeline Audit Report

**Audit Date:** 2026-12-02  
**Server Verified:** `uvicorn app.main:app --host 127.0.0.1 --port 8011` (`GET /api/v1/health -> 200 OK`, `model_loaded: true`)

---

## 1. Loaded Production Checkpoints, Versions & Hardware Status

| Engine | Singleton / Class | Loaded Checkpoint Path | Model Name | Version | Architecture | Device | Status |
|---|---|---|---|---|---|---|---|
| **1. Sentiment** | `tf_engine` (`TFInferenceEngine`) | `models/sentiment_roberta_v3_amazon_sst` | `roberta-base-amazon-sst5-v3` | `3.0.0` | `roberta` (`RobertaForSequenceClassification`, 3-class, `T=1.3242`, `thr=0.60`) | `cuda:0` | `is_warm=True` |
| **2. ABSA (ATE + ALSC)** | `absa_service` (`ABSAService`) | `models/absa/ate` + `models/absa/alsc` | `DeBERTa-v3-ABSA-Modular` | `v2.0.0` | `deberta-v2` (TokenClassifier + Cross-Encoder) | `cuda` | `is_ready=True` |
| **3. Emotion** | `emotion_service` (`EmotionDetectionService`) | `models/emotion` | `RoBERTa-GoEmotions-MultiLabel` | `v2.0.0-finetuned-cuda` | `roberta` (28-class Multi-Label Sigmoid) | `cuda` | `is_ready=True` |
| **4. Topic Discovery** | `TopicDiscoveryService.get_instance()` | `models/topics/embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` | `v1.0.0` | `bert` (384-d) + `TruncatedSVD` + `HDBSCAN` | `cpu` | `is_ready=True` |

---

## 2. Stale Paths, Cached Models & Fallback Audit

- **Sentiment**: `DEFAULT_CHECKPOINT_DIR = "models/sentiment_roberta_v3_amazon_sst"` exists and loads directly; `FALLBACK_CHECKPOINT_DIR = "models/sentiment_distilbert_v2_amazon_sst"` is **not** loaded unless the primary RoBERTa directory is missing.
- **ABSA**: `local_ate_dir = "models/absa/ate"` and `local_alsc_dir = "models/absa/alsc"` load with `local_files_only=True`; `models/absa/alsc_v1_backup/` is isolated and never referenced by `ABSAService`.
- **Emotion**: `MODEL_LOCAL_DIR = "models/emotion"` loads with `local_files_only=True`; `models/emotion_v2_backup/` and `models/phase3_experiments/` are isolated and never referenced by `EmotionDetectionService`.
- **Topic Discovery**: `MODEL_LOCAL_DIR = "models/topics/embedding_model"` loads strictly from local disk on CPU (`0` GPU VRAM). Note: `review_embeddings` DB table caches embeddings by SHA-256 of normalized text; any newly discovered topic run uses the updated adaptive `SVD(10)` + `HDBSCAN` parameters.

---

## 3. Frontend API Wiring Verification

- Verified in `frontend/src/services/api.ts` (lines 39–76) and `frontend/vite.config.ts` (lines 10–15):
  - `API_BASE_URL = '/api/v1'` proxied to `http://localhost:8000` in Vite dev server.
  - `predictSentiment()` posts to `/api/v1/predict` and normalizes both uppercase (`POSITIVE`, `NEUTRAL`, `NEGATIVE`) and lowercase probability keys.

---

## 4. Live FastAPI Verification Results (`port 8011`)

| Endpoint | Input | HTTP | Live Output Summary |
|---|---|---|---|
| `GET /api/v1/health` | — | `200` | `{"status": "OK", "model_loaded": true}` |
| `POST /api/v1/predict` | `"I expected better quality, but it works fine."` | `200` | `NEUTRAL` (`0.7875`, `is_uncertain=false`, `33.94ms`) |
| `POST /api/v1/absa/analyze` | `"Fast charging works well, though the screen brightness is disappointing."` | `200` | `Fast charging` -> `POSITIVE` (`0.9858`), `screen brightness` -> `NEGATIVE` (`0.9839`), `v2.0.0`, `143.12ms` |
| `POST /api/v1/absa/analyze` | `"Sound quality is crisp, however Bluetooth connectivity drops constantly."` | `200` | `Sound quality` -> `POSITIVE` (`0.9863`), `Bluetooth connectivity` -> `NEGATIVE` (`0.9849`), `v2.0.0`, `99.78ms` |
| `POST /api/v1/emotion/analyze` | `"This device makes me furious and annoyed, but I am very grateful for the quick refund."` | `200` | `Frustration / Anger` (`annoyance=0.6067`), `Satisfaction / Gratitude` (`gratitude=0.7539`), `v2.0.0-finetuned-cuda`, `14.43ms` |
| `POST /api/v1/intelligence/analyze` | `"The battery life is great, though the plastic quality feels cheap and I am disappointed."` | `200` | `NEUTRAL` (`0.7381`, `39.24ms`) + unified ABSA/Emotion/Topic payload |
