# Phase 2 Deep Error Analysis Report — Baseline DistilBERT (`sentiment_distilbert_v2_amazon_sst`)

## 1. Executive Summary & Audit Reproduction

Independent reproduction of `models/sentiment_distilbert_v2_amazon_sst` (with `T = 1.4522` from `calibration_config.json`) on `data/processed_sentiment/*.jsonl` exactly matches the reported metrics:

| Split | N | Accuracy | Macro F1 | Weighted F1 | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 2,121 | 0.7393 | 0.7254 | 0.7400 | 0.7576 | 0.5805 | 0.8382 |
| Combined Test | 3,232 | 0.7438 | 0.7165 | 0.7470 | 0.7796 | 0.5275 | 0.8424 |
| Amazon Test | 1,022 | 0.7896 | 0.7910 | 0.7909 | 0.7851 | 0.7167 | 0.8713 |
| SST-5 Test | 2,210 | 0.7226 | 0.6592 | 0.7278 | 0.7775 | 0.3680 | 0.8320 |

### Resolution of the 10,214 vs 10,212 Amazon Discrepancy
In `backend/app/datasets/amazon_sst_pipeline.py` (lines 239–243):
1. `deduplicate_and_resolve_conflicts(amazon_raw)` removed 247 duplicates and 39 contradictory-label records, leaving **10,214** records (`amazon_2023.dedup.remaining = 10214` in `dataset_audit.json`).
2. Immediately afterward, line 243 filtered out Amazon records whose normalized alphanumeric fingerprint overlapped with any SST-5 train/val/test record (`amazon_clean = [r for r in amazon_clean if r["fp"] not in all_sst_fps]`).
3. Exactly **2** Amazon records matched SST-5 fingerprints and were removed for leakage prevention, leaving **10,212** records split 80/10/10 into `train` (8,169), `val` (1,021), and `test` (1,022).

---

## 2. Error Pair & Category Breakdown (Combined Test, 828 Errors / 3,232 Samples)

**88.0% of all errors (729 / 828) involve the NEUTRAL boundary:**

| Error Pair | Count | Share of Errors |
|---|---:|---:|
| `NEGATIVE -> NEUTRAL` | 253 | 30.6% |
| `NEUTRAL -> NEGATIVE` | 180 | 21.7% |
| `POSITIVE -> NEUTRAL` | 153 | 18.5% |
| `NEUTRAL -> POSITIVE` | 143 | 17.3% |
| `NEGATIVE -> POSITIVE` | 59 | 7.1% |
| `POSITIVE -> NEGATIVE` | 40 | 4.8% |

Heuristic error category counts across the 828 errors:
- `contrastive_or_mixed`: 240 (29.0%)
- `ambiguous_low_confidence` (`max_prob < 0.60`): 145 (17.5%)
- `negation`: 121 (14.6%)
- `short_sentence` (`< 10 words`): 107 (12.9%)
- `sst5_neutral_subjectivity`: 104 (12.6%)
- `domain_or_lexical_cue`: 87 (10.5%)
- `long_review` (`>= 40 words`): 16 (1.9%)
- `amazon_3star_mixed_or_noisy`: 8 (1.0%)

---

## 3. Representative Failure Cases (Observed from `phase1_2_audit_and_error_analysis.json`)

| Text (truncated if long) | Actual | Predicted | Probabilities (NEG / NEU / POS) | Source | Error Category | Likely Reason |
|---|---|---|---|---|---|---|
| `"an extraordinary swedish film about the soul adventure of marriage -- the kind of intimate and character-driven film that bille august does best ."` | NEUTRAL | POSITIVE | 0.0420 / 0.0667 / 0.8912 | `sst5` (raw=2) | `sst5_neutral_subjectivity` | Strong positive lexical cues (`extraordinary`, `best`) in an SST-5 label-2 critic fragment. |
| `"a gorgeous , somnolent show that is splendidly mummified and thoroughly unsurprising ."` | NEUTRAL | POSITIVE | 0.0482 / 0.0659 / 0.8859 | `sst5` (raw=2) | `sst5_neutral_subjectivity` | Mixed/literary irony (`gorgeous, somnolent`, `splendidly mummified`); model anchors on positive adjectives. |
| `"engrossing and affecting , if ultimately not quite satisfying ."` | NEUTRAL | POSITIVE | 0.0428 / 0.0836 / 0.8736 | `sst5` (raw=2) | `negation` / `contrastive` | Qualified praise (`not quite satisfying`) softens positive opening; model misses hedging scope. |
| `"perfectly enjoyable , instantly forgettable , nothing to write home about ."` | NEUTRAL | POSITIVE | 0.0535 / 0.0754 / 0.8712 | `sst5` (raw=2) | `sst5_neutral_subjectivity` | Balanced praise + dismissal; model weights `perfectly enjoyable` too heavily. |
| `"when the first few villians are introduced as `` spider '' and `` snake '' you know you 're in for a real winner , creativity at its peak ."` | NEGATIVE | POSITIVE | 0.0496 / 0.0798 / 0.8706 | `sst5` (raw=1) | `sarcasm` / `domain_or_lexical_cue` | Sarcastic praise (`real winner, creativity at its peak`) inverted by context. |
| `"Fast cooking but lots to learn.. ... Just eight days after it arrived the cooktop failed ... I would not recommend this range to anyone."` | NEGATIVE | POSITIVE | 0.0482 / 0.0747 / 0.8770 | `amazon_2023_Appliances` (raw=1.0) | `long_review` / `truncation` | Positive first ~250 tokens; failure and 1-star verdict appear after the `max_length=256` cutoff. |

---

## 4. Root-Cause Diagnosis

1. **Dataset Source & Label-Definition Mismatch (Primary Driver)**:
   - Amazon 3-star reviews (2,724 train) are explicit mixed/lukewarm product evaluations (`Neutral F1 = 0.7167`).
   - SST-5 label 2 (1,621 train, 19.0% of SST-5) consists of movie-critic sentences with high annotator subjectivity, literary irony, and factual/hedged prose (`Neutral F1 = 0.3680`).
   - In SST-5 test, 183 NEG and 111 POS examples are misclassified as NEUTRAL (precision 0.3438), while 121 NEU are predicted NEG and 114 NEU are predicted POS (recall 0.3959).
2. **Class Imbalance & Naive Inverse-Frequency Weighting**:
   - Combined train has NEG=6,030, NEU=4,345, POS=6,323. Global inverse-frequency weights boost NEUTRAL uniformly across both sources, inflating false-positive NEUTRAL predictions on SST-5 NEG/POS without fixing SST-5 neutral representation.
3. **Training Instability / Overfitting**:
   - In `exp1_lr2e5_ls005`, `val_loss` increased every epoch (`0.7233 -> 0.7463 -> 0.7684 -> 0.8055`) while `train_loss` dropped (`0.8345 -> 0.4427`). Selecting epoch 4 by Macro F1 produced an overconfident checkpoint requiring `T = 1.4522`.
4. **Sequence Truncation (`max_length = 256`)**:
   - 3.02% of train (504/16,698), 3.21% of val (68/2,121), and 1.89% of test (61/3,232) exceed 256 tokens (up to 3,258 tokens), causing late-review sentiment reversals in Amazon reviews to be truncated away.
5. **Model Capacity**:
   - DistilBERT (6 layers, 67M params, uncased, no disentangled relative attention) struggles with subtle contrastive clauses (`but`, `although`, `yet`), negation scope, and literary sarcasm compared to `roberta-base` or `microsoft/deberta-v3-small`.

---

## 5. Implications for Phase 3–5

- **Do not** simply increase global neutral class weight (it will further hurt SST-5 NEG/POS precision).
- **Do** test source-aware / domain-balanced sampling and carefully tuned class weights / focal loss / label smoothing in controlled single-variable experiments.
- **Do** test longer sequence length (`max_length=384` or head+tail truncation) to fix long-review truncation.
- **Do** compare `distilbert-base-uncased` against `roberta-base` and `microsoft/deberta-v3-small` on the exact same splits under RTX 3050 4GB memory-efficient training (FP16 + gradient accumulation + dynamic padding).
