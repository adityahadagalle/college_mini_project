# End-to-End Sentiment Engine Retraining, Evaluation & Production Integration Report

## 1. Dataset Versions, Cleaning & Leakage-Resistant Splits

| Dataset | Source | Raw / Scanned | Cleaned & Deduped | Train | Validation | Test |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SST-5** | `SetFit/sst5` (official splits) | 11,855 | 11,839 (10 dups removed) | 8,529 | 1,100 | 2,210 |
| **Amazon Reviews 2023** | `McAuley-Lab/Amazon-Reviews-2023` (`Software`, `All_Beauty`, `Digital_Music`, `Appliances`) | 57,870 scanned $\rightarrow$ 10,500 balanced | 10,214 (247 dups, 39 conflicts dropped) | 8,169 | 1,021 | 1,022 |
| **Combined** | Balanced Amazon + SST-5 | — | 22,051 | **16,698** | **2,121** | **3,232** |

- **Label Mapping (3-Class):** `0 = NEGATIVE` (Amazon 1–2★; SST-5 0–1), `1 = NEUTRAL` (Amazon 3★; SST-5 2), `2 = POSITIVE` (Amazon 4–5★; SST-5 3–4).
- **Combined Class Distribution:** Train (`NEG=6,030`, `NEU=4,345`, `POS=6,323`), Val (`NEG=769`, `NEU=568`, `POS=784`), Test (`NEG=1,253`, `NEU=730`, `POS=1,249`).
- **Leakage Check:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (alphanumeric fingerprint deduplication prior to splitting).

---

## 2. Model Architecture & Training Experiments

- **Architecture:** `distilbert-base-uncased` (`DistilBertForSequenceClassification`, 3 labels, `max_length=256`, dynamic padding, FP16 mixed precision on NVIDIA RTX 3050 4 GB VRAM, `batch_size=16`, `grad_accum=2`, `weight_decay=0.01`, class-weighted `CrossEntropyLoss` `[0.9231, 1.2810, 0.8803]`, `seed=42`).
- **Experiment Comparison (Selected Strictly by Validation Macro F1):**
  - `exp1_lr2e5_ls005` (`lr=2e-5`, `label_smoothing=0.05`, Epoch 4): **Val Macro F1 = `0.7254`** (`Val Acc = 0.7393`, `NEG=0.7576`, `NEU=0.5805`, `POS=0.8382`) — **Selected**.
  - `exp2_lr3e5_ls000` (`lr=3e-5`, `label_smoothing=0.00`, Epoch 3): Val Macro F1 = `0.7215` (`Val Acc = 0.7355`).
- **Checkpoint Size:** `256.15 MB` at [models/sentiment_distilbert_v2_amazon_sst](file:///C:/Users/adity/Downloads/sentiment-intelligence-platform-main/models/sentiment_distilbert_v2_amazon_sst). Previous checkpoint backed up at `models/sentiment_backup_before_retrain/`.

---

## 3. Baseline vs New Model Comparison

| Evaluation Set | Model | N | Accuracy | Macro F1 | Weighted F1 | ECE | Brier Score | Latency (ms/sample) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined Held-Out Test** | **DistilBERT v2 (Calibrated)** | 3,232 | **0.7438** | **0.7165** | **0.7470** | **0.0513** | **0.3552** | **1.47** |
| **Amazon Held-Out Test** | **DistilBERT v2 (Calibrated)** | 1,022 | **0.7896** | **0.7910** | **0.7909** | 0.0449 | 0.3011 | — |
| **SST-5 Held-Out Test** | **DistilBERT v2 (Calibrated)** | 2,210 | **0.7226** | **0.6592** | **0.7278** | 0.0588 | 0.3802 | — |
| **Stratified Test Subset** | Baseline (`facebook/bart-large-mnli`) | 600 | 0.6000 | 0.5105 | 0.5105 | 0.2070 | 0.5828 | 85.52 |

### Per-Class Performance (Combined Test, N = 3,232)
- **NEGATIVE (N=1,253):** Precision `0.8105`, Recall `0.7510`, F1 `0.7796`
- **NEUTRAL (N=730):** Precision `0.5006`, Recall `0.5575`, F1 `0.5275` (vs. Baseline `0.1000` F1 / `0.055` Recall)
- **POSITIVE (N=1,249):** Precision `0.8394`, Recall `0.8455`, F1 `0.8424`

### Confusion Matrix (Combined Test: Rows = True [NEG, NEU, POS], Cols = Pred)
- `NEGATIVE`: `[941, 253, 59]`
- `NEUTRAL`: `[180, 407, 143]`
- `POSITIVE`: `[40, 153, 1056]`

---

## 4. Calibration & Uncertainty Threshold

- **Temperature Scaling (fitted on Validation logits only):** $T = 1.4522$
  - Validation ECE: `0.1068` $\rightarrow$ **`0.0299`** | Brier: `0.3919` $\rightarrow$ `0.3719`
  - Combined Test ECE: `0.0915` $\rightarrow$ **`0.0513`** | Brier: `0.3703` $\rightarrow$ `0.3552`
- **Uncertainty Threshold:** `confidence < 0.60` (on validation set, flags `18.76%` of samples where accuracy is `51.01%`, while remaining `81.24%` confident predictions achieve `79.22%` accuracy).

---

## 5. Generalization Slices & Error Analysis (Combined Test)

- **Short (<10 words, N=518):** Acc `0.7490`, Macro F1 `0.7208`
- **Long (>=40 words, N=487):** Acc `0.7392`, Macro F1 `0.7416`
- **Negation present (N=851):** Acc `0.7227`, Macro F1 `0.7187`
- **Contrast words (`but`/`although`/`however`, N=801):** Acc `0.7004`, Macro F1 `0.7051`
- **Expressive punctuation (N=558):** Acc `0.7832`, Macro F1 `0.7682`
- **Strongly Negative (raw 1★ / SST 0, N=477):** Acc `0.8595`
- **Strongly Positive (raw 5★ / SST 4, N=659):** Acc `0.9181`
- **Primary Error Modes:** `NEG→NEU` (253), `NEU→NEG` (180), `POS→NEU` (153), `NEU→POS` (143), whereas extreme polarity flips (`NEG→POS` = 59, `POS→NEG` = 40) are rare (<3.1%). Inspection shows high-confidence neutral errors stem mainly from mixed-polarity 3-star Amazon reviews (e.g., positive hardware + loud noise) and subtle/sarcastic SST-5 label `2` phrases.

---

## 6. Reproducibility & Running the Application

1. **Reproduce Dataset Preparation:**
   ```powershell
   $env:PYTHONPATH="backend"; backend\.venv\Scripts\python.exe backend\app\datasets\amazon_sst_pipeline.py
   ```
2. **Reproduce Training:**
   ```powershell
   $env:PYTHONPATH="backend"; backend\.venv\Scripts\python.exe backend\app\training\retrain_sentiment.py
   ```
3. **Reproduce Evaluation & Calibration:**
   ```powershell
   $env:PYTHONPATH="backend"; backend\.venv\Scripts\python.exe backend\app\training\evaluate_sentiment.py
   ```
4. **Run Updated FastAPI Backend:**
   ```powershell
   cd backend; .venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
   ```
