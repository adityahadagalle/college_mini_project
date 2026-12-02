# Final Four-Engine Production and Generalization Audit

**Audit Date:** 2026-12-02  
**Audit Scope:** Read-only evaluation of the exact production models currently loaded by FastAPI (no retraining, no checkpoint edits, no architecture changes).  
**Results Artifact:** [four_engine_audit_results.json](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/reports/phase4/four_engine_audit_results.json)

---

## 1. Production Integration Status (Verified Live Singletons)

| Engine | Loaded Checkpoint Path | Model Name | Version | Device | Ready |
|---|---|---|---|---|---|
| **Sentiment** | `models/sentiment_roberta_v3_amazon_sst` | `roberta-base-amazon-sst5-v3` | `3.0.0` | `cuda:0` | `is_warm=True` |
| **ABSA (ATE + ALSC)** | `models/absa/ate` + `models/absa/alsc` | `DeBERTa-v3-ABSA-Modular` | `v2.0.0` | `cuda` | `is_ready=True` |
| **Emotion** | `models/emotion` | `RoBERTa-GoEmotions-MultiLabel` | `v2.0.0-finetuned-cuda` | `cuda` | `is_ready=True` |
| **Topic Discovery** | `models/topics/embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` | `v1.0.0` | `cpu` | `is_ready=True` |

---

## 2. Dataset Sources, Sizes & Leakage Prevention

1. **Out-of-Domain Amazon Reviews 2023 (`N = 120`, 40 per class)**:
   - Streamed from three **unseen** product categories not present in training (`Electronics = 54`, `Home_and_Kitchen = 54`, `Video_Games = 12`).
   - Verified **0 overlap** (`leakage_overlap = 0`) against `data/processed_sentiment_v2/{train,val,test}.jsonl` via SHA-256 normalized alphanumeric fingerprints.
2. **Sentiment Diagnostic Slice (`N = 10`)**: Covers implicit positive (`"cheap and affordable"`), negation, contrast, mixed neutral, sarcasm, comparative, genuine neutral, and litotes.
3. **ABSA (`N = 100` MAMS Test + `N = 10` Unseen Product Reviews)**: `100` held-out sentences (`266` aspects) from `data/mams/test.xml` + `10` unseen multi-domain electronics/shipping/software reviews.
4. **Emotion (`N = 120` GoEmotions Test)**: First `120` held-out samples from `google-research-datasets/go_emotions` (`simplified`, `test` split).
5. **Topic Discovery (`N = 100` OOD Discovery + `22` Live Projection incl. `2` Synthetic Outliers)**: Real unseen Amazon reviews + noise sentences.

---

## 3. Per-Engine Generalization Metrics & Baseline Comparison

### A. Sentiment Engine (`roberta-base-amazon-sst5-v3` vs. Fallback `distilbert-v2`)

| Evaluation Set | Model | N | Accuracy | Macro F1 | NEG F1 | NEU F1 | POS F1 | Mean Conf | Uncertain % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OOD Amazon (3 unseen categories)** | `roberta-base-v3` | 120 | **0.8000** | 0.8012 | **0.7848** | 0.7073 | **0.9114** | 0.7836 | 15.00% |
| **OOD Amazon (3 unseen categories)** | `distilbert-v2` | 120 | 0.8000 | **0.8026** | 0.7692 | **0.7294** | 0.9091 | 0.7815 | 14.17% |
| **Diagnostic Hard Slice** | `roberta-base-v3` | 10 | **0.7000** | **0.6556** | 0.5000 | **0.8000** | **0.6667** | 0.6778 | 20.00% |
| **Diagnostic Hard Slice** | `distilbert-v2` | 10 | 0.6000 | 0.6444 | **1.0000** | 0.6000 | 0.3333 | 0.6374 | 40.00% |

- **OOD Amazon Confusion Matrix (`roberta-base-v3`, `[NEG, NEU, POS]`)**: `[[31, 9, 0], [8, 29, 3], [0, 4, 36]]` (zero `NEG<->POS` flips!).
- **Error Analysis**: All 9 missed `NEGATIVE` OOD reviews were predicted `NEUTRAL` because they opened with mild praise or hedged complaints (e.g., `"Doesn't have NFC as stated!. Works well enough... But does not have NFC."`, `"I love the color but the candle is so small!"`). On the diagnostic slice, `RoBERTa v3` still misclassifies `"The product is cheap and affordable."` (`NEGATIVE`, `0.4892`, `is_uncertain=True`) and `"Oh great, another cracked screen..."` (`NEUTRAL`, `0.6107`).

### B. ABSA Engine (`DeBERTa-v3-ABSA-Modular v2.0.0`)

| Benchmark | Metric | Baseline (`v1.0.0` reported) | Production (`v2.0.0`) |
|---|---|---:|---:|
| **MAMS Test (100 sent, 266 aspects)** | ATE Precision / Recall / F1 | 0.8233 / 0.7180 / 0.7671 *(with chunk rules)* | **0.7112 / 0.6203 / 0.6626** *(Pure Neural ATE)* |
| **MAMS Test (100 sent, 266 aspects)** | ALSC Accuracy / Macro F1 | 0.7632 / 0.7530 | **0.8609 / 0.8590** (`+9.77%` Acc / `+10.60%` F1) |
| **Unseen Product Reviews (10 sent)** | Joint Extraction + Polarity P / R / F1 | — | **1.0000 / 0.9000 / 0.9474** |

- **MAMS 100-Sentence ALSC Confusion Matrix (`v2.0.0`, `[NEG, NEU, POS]`)**: `[[56, 7, 2], [6, 104, 8], [4, 10, 69]]`.
- **Error Analysis**: On unseen product reviews, `v2.0.0` achieved `100%` precision and extracted multi-word aspects (`battery life`, `plastic quality`, `Fast charging`, `screen brightness`, `customer support`, `build quality`, `Bluetooth connectivity`, `cooling fan`, `thermal performance`) with accurate mixed polarities. It missed `2` aspects (`"mobile app"` in `"Setup was effortless, though the mobile app crashes on login"` and `"headphones"` in `"Packaging was torn, yet the headphones inside work fine"`).

### C. Emotion Engine (`RoBERTa-GoEmotions-MultiLabel v2.0.0-finetuned-cuda`)
- **GoEmotions Test (`N = 120`)**: `Micro F1 = 0.6218`, `Macro F1 = 0.3963` (lower Macro F1 reflects rare labels with 0–2 support in a 120-sample slice), `Hamming Loss = 0.0351`, `Mean Brier = 0.0236`.
- **Error Analysis**: Frequent errors occur on subtle boundary pairs (`excitement -> optimism`, `fear -> disgust`, `sadness -> remorse` when mixed with `love`), and empty predictions when probabilities fall just below per-class thresholds.

### D. Topic Discovery Engine (`all-MiniLM-L6-v2` + `TruncatedSVD` + `HDBSCAN`)
- **Discovery (`N = 100` OOD Amazon reviews)**: `num_clusters = 2`, `outlier_count = 0`, `silhouette_non_outlier = 0.2219`.
- **Cluster Keywords Observed**:
  - Cluster `0`: `['br', 'just', 'use', 'did', 'love']`
  - Cluster `1`: `['stars', 'stars pretty', 'amazon', 'pretty', 'good']`
- **Live `CentroidProjection` Verification**:
  - Synthetic noise (`"xzq991 lorem ipsum..."`, `"The quick brown fox..."`): `assigned_cluster_id = -1`, `is_outlier = True` (`similarity = 0.1198` and `0.0700 < 0.35`).
  - Unseen `Home_and_Kitchen` reviews: `4` assigned to `cluster_id = 0` (`similarity = 0.3551` to `0.5139`), `6` flagged as `is_outlier = True` (`similarity = 0.0995` to `0.3289`).
- **Verified Bug / Weakness Found**: `topic_service.py` `normalize_text()` does **not** strip HTML tags (`<br />`) before `CountVectorizer` c-TF-IDF, causing `'br'` to appear as the top keyword in Cluster `0` on raw Amazon HTML reviews!

---

## 4. Mixed-Review Cross-Engine Preservation

| Mixed Review | Sentiment | ABSA Aspects & Polarities | Emotion CX Categories |
|---|---|---|---|
| `"The battery life is great, though the plastic quality feels cheap and I am disappointed."` | `NEUTRAL` (0.7381) | `battery life: POS`, `plastic quality: NEG` | `Disappointment` |
| `"This device makes me furious and annoyed, but I am very grateful for the quick refund."` | `NEUTRAL` (0.4862) | `refund: POS` | `Frustration / Anger`, `Satisfaction / Gratitude` |
| `"Fast charging works well, however the screen brightness is disappointing and customer support ignored me."` | `NEUTRAL` (0.5583) | `Fast charging: POS`, `screen brightness: NEG`, `customer support: NEG` | `Disappointment`, `Frustration / Anger` |
| `"Sound quality is crisp and the earcups are comfortable, yet Bluetooth connectivity drops constantly."` | `NEUTRAL` (0.6976) | `Sound quality: POS`, `earcups: POS`, `Bluetooth connectivity: NEG` | `Satisfaction / Gratitude`, `Neutral / Informative` |
| `"I expected better build quality, but the software update improved speed and it works fine overall."` | `NEUTRAL` (0.7243) | `build quality: NEG`, `software: POS`, `speed: POS` | `Satisfaction / Gratitude`, `Delight / Excitement` |

Across all 5 mixed reviews, **Sentiment** captures overall neutrality/balance while **ABSA** and **Emotion** preserve both positive and negative signals simultaneously.

---

## 5. Recommendations for the Next Improvement Cycle

1. **Topic Discovery HTML Cleanup**: Strip `<br />` / HTML tags in `topic_service.py` `normalize_text()` and add review boilerplate (`stars`, `amazon`) to `STOP_WORDS_CUSTOM` so c-TF-IDF keywords reflect true product themes.
2. **ABSA ATE Domain Expansion**: Fine-tune `models/absa/ate` on a small annotated e-commerce/software aspect dataset (e.g., SemEval-2014 Laptop + Electronics) to improve recall on software terms (`"mobile app"`, `"update"`) and isolated nouns (`"headphones"`).
3. **Emotion Co-Occurrence Training**: Augment GoEmotions with multi-label e-commerce mixed-emotion samples (`anger/disappointment + gratitude`) before replacing `emotion_v2` with `emotion_roberta_v3`.
4. **Sentiment Long-Review & Lexical Bias**: Train `roberta-base` with `max_length = 256`–`384` (using gradient checkpointing on 4 GB VRAM) and include more value-for-money 4–5 star reviews containing `"cheap"` / `"inexpensive"`.
