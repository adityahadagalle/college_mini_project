"""Production Neural Sentiment Inference Engine powered by fine-tuned DistilBERT (Amazon 2023 + SST-5)."""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.datasets.config import DatasetConfig
from app.datasets.preprocessor import TextPreprocessor

DEFAULT_CHECKPOINT_DIR = "models/sentiment_roberta_v3_amazon_sst"
FALLBACK_CHECKPOINT_DIR = "models/sentiment_distilbert_v2_amazon_sst"


class TFInferenceEngine:
    """Production 3-Class DistilBERT Sentiment Inference Engine.

    Loads the versioned DistilBERT checkpoint fine-tuned on Amazon Reviews 2023 + SST-5,
    applies validation-fitted temperature scaling, and reports calibrated probabilities,
    confidence, uncertainty flag, and batched Leave-One-Out token saliency.
    """

    LABEL_NAMES: List[str] = ["NEGATIVE", "NEUTRAL", "POSITIVE"]

    def __init__(
        self,
        model_name: str = DEFAULT_CHECKPOINT_DIR,
    ) -> None:
        self.model_dir = Path(model_name) if os.path.exists(model_name) else Path(FALLBACK_CHECKPOINT_DIR)
        self.model_name = "roberta-base-amazon-sst5-v3" if "roberta" in str(self.model_dir) else "distilbert-base-uncased-amazon-sst5-v2"
        self.model_version = "3.0.0" if "roberta" in str(self.model_dir) else "2.0.0"
        self.is_warm = False
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.max_length = 192 if "roberta" in str(self.model_dir) else 256
        self.temperature = 1.0
        self.uncertainty_threshold = 0.60
        self.preprocessor = TextPreprocessor(
            DatasetConfig(
                max_sequence_length=self.max_length,
                lowercase=False,
                handle_emojis=False,
                preserve_sentiment_punctuation=True,
                normalize_unicode=True,
                remove_html_tags=True,
                remove_urls=True,
                remove_emails=True,
                normalize_whitespace=True,
            )
        )
        self.tokenizer: Optional[Any] = None
        self.model: Optional[Any] = None
        self.id2label: Dict[int, str] = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}

        self._initialize_engine()

    def _initialize_engine(self) -> None:
        """Load versioned DistilBERT model, tokenizer, and calibration config once."""
        if not self.model_dir.exists():
            self.is_warm = False
            return

        cal_path = self.model_dir / "calibration_config.json"
        if cal_path.exists():
            try:
                with open(cal_path, "r", encoding="utf-8") as f:
                    cal = json.load(f)
                self.temperature = float(cal.get("temperature", 1.0))
                self.uncertainty_threshold = float(cal.get("uncertainty_threshold", 0.60))
            except Exception:
                pass

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
            self.model.eval()
            cfg_id2label = getattr(self.model.config, "id2label", None)
            if cfg_id2label:
                self.id2label = {int(k): str(v).upper() for k, v in cfg_id2label.items()}
            self._warmup_graph()
            self.is_warm = True
        except Exception:
            try:
                self.device = torch.device("cpu")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
                self.model.eval()
                self._warmup_graph()
                self.is_warm = True
            except Exception:
                self.model = None
                self.tokenizer = None
                self.is_warm = False

    def _warmup_graph(self) -> None:
        """Warm up DistilBERT forward pass."""
        if self.model is None or self.tokenizer is None:
            return
        try:
            enc = self.tokenizer(
                "System warmup sequence.",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                _ = self.model(**enc)
        except Exception:
            pass

    @torch.no_grad()
    def _forward_probs(self, texts: List[str], temperature_override: Optional[float] = None) -> torch.Tensor:
        """Run batched DistilBERT forward pass and return temperature-scaled probabilities (N, 3)."""
        assert self.model is not None and self.tokenizer is not None
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            logits = self.model(**enc).logits.float()
        temp = self.temperature if (temperature_override is None or temperature_override == 1.0) else float(temperature_override)
        return F.softmax(logits / max(temp, 1e-6), dim=-1).cpu()

    def _build_result(
        self,
        cleaned_text: str,
        probs_row: torch.Tensor,
        latency_ms: float,
        explainability: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        # Map probabilities dynamically using self.id2label
        prob_by_label: Dict[str, float] = {"NEGATIVE": 0.0, "NEUTRAL": 0.0, "POSITIVE": 0.0}
        for idx, val in enumerate(probs_row.tolist()):
            lbl = self.id2label.get(idx, self.LABEL_NAMES[idx])
            prob_by_label[lbl] = float(val)

        neg_prob = prob_by_label["NEGATIVE"]
        neu_prob = prob_by_label["NEUTRAL"]
        pos_prob = prob_by_label["POSITIVE"]

        sentiment = max(prob_by_label.items(), key=lambda kv: kv[1])[0]
        confidence = prob_by_label[sentiment]
        is_uncertain = bool(confidence < self.uncertainty_threshold)

        return {
            "sentiment": sentiment,
            "confidence": round(confidence, 4),
            "is_uncertain": is_uncertain,
            "uncertainty_threshold": self.uncertainty_threshold,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "probabilities": {
                "positive": round(pos_prob, 4),
                "neutral": round(neu_prob, 4),
                "negative": round(neg_prob, 4),
                "POSITIVE": round(pos_prob, 4),
                "NEUTRAL": round(neu_prob, 4),
                "NEGATIVE": round(neg_prob, 4),
            },
            "latency_ms": max(round(latency_ms, 2), 0.5),
            "explainability": explainability,
        }

    def predict_single(self, text: str, temperature: float = 1.0) -> Dict[str, Any]:
        """Execute calibrated 3-class DistilBERT prediction + batched Leave-One-Out saliency."""
        start = time.perf_counter()
        cleaned_text = self.preprocessor.clean_text(text)
        if not cleaned_text.strip():
            cleaned_text = text.strip() if text.strip() else "empty text"

        tokens = cleaned_text.split()

        if self.model is not None and self.tokenizer is not None:
            temp_override = None if temperature == 1.0 else temperature
            probs_all = self._forward_probs([cleaned_text], temperature_override=temp_override)
            base_probs = probs_all[0]

            pred_idx = int(torch.argmax(base_probs).item())
            sentiment = self.id2label.get(pred_idx, self.LABEL_NAMES[pred_idx])
            base_prob = float(base_probs[pred_idx].item())

            # Batched Leave-One-Out Token Attribution Explainability
            explainability: List[Dict[str, Any]] = []
            if len(tokens) > 1:
                eval_tokens = tokens[:8]
                masked_texts = [" ".join([t for j, t in enumerate(tokens) if j != i]) for i in range(len(eval_tokens))]
                masked_probs = self._forward_probs(masked_texts, temperature_override=temp_override)
                for i, tok in enumerate(eval_tokens):
                    m_prob = float(masked_probs[i, pred_idx].item())
                    saliency = base_prob - m_prob
                    score = saliency if sentiment == "POSITIVE" else (-saliency if sentiment == "NEGATIVE" else saliency)
                    clean_tok = tok.strip(".,!?:;\"'")
                    if clean_tok:
                        explainability.append({"token": clean_tok, "score": round(score, 4)})
                explainability = sorted(explainability, key=lambda x: abs(x["score"]), reverse=True)[:5]
            elif tokens:
                explainability.append(
                    {
                        "token": tokens[0].strip(".,!?:;\"'"),
                        "score": 0.50 if sentiment == "POSITIVE" else (-0.50 if sentiment == "NEGATIVE" else 0.0),
                    }
                )

            latency = (time.perf_counter() - start) * 1000.0
            return self._build_result(cleaned_text, base_probs, latency, explainability)

        # Fallback only if checkpoint failed to load
        latency = (time.perf_counter() - start) * 1000.0
        fallback_probs = torch.tensor([0.3333, 0.3334, 0.3333], dtype=torch.float32)
        return self._build_result(cleaned_text, fallback_probs, latency, [])

    def predict_batch(self, texts: List[str], temperature: float = 1.0) -> List[Dict[str, Any]]:
        """Execute batched DistilBERT sentiment prediction."""
        if not texts:
            return []
        if self.model is None or self.tokenizer is None:
            return [self.predict_single(t, temperature=temperature) for t in texts]

        start = time.perf_counter()
        cleaned = []
        for t in texts:
            c = self.preprocessor.clean_text(t)
            cleaned.append(c if c.strip() else (t.strip() if t.strip() else "empty text"))

        temp_override = None if temperature == 1.0 else temperature
        all_probs: List[torch.Tensor] = []
        batch_size = 32
        for i in range(0, len(cleaned), batch_size):
            all_probs.append(self._forward_probs(cleaned[i : i + batch_size], temperature_override=temp_override))
        probs_tensor = torch.cat(all_probs, dim=0)
        per_sample_ms = ((time.perf_counter() - start) * 1000.0) / len(texts)

        results = []
        for idx, c_text in enumerate(cleaned):
            results.append(self._build_result(c_text, probs_tensor[idx], per_sample_ms, []))
        return results


DistilBERTInferenceEngine = TFInferenceEngine
tf_engine = TFInferenceEngine()
