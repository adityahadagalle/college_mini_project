"""Phase 3 ABSA Controlled Experiment: Aspect Extraction Strategies (A/B/C) & Hard-Example Audit."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path("backend").resolve()))
from app.datasets.absa_dataset import ABSADatasetLoader, POLARITY_TO_ID
from app.services.absa_service import ABSAService, GENERIC_NON_ASPECTS, TIME_UNITS

OUT_DIR = Path("reports/phase3")

JUNK_PRONOUNS = {
    "this", "that", "these", "those", "it", "its", "they", "them",
    "we", "us", "i", "me", "you", "he", "him", "she", "her",
    "which", "who", "what", "where", "something", "anything", "nothing", "everything",
}

ABSA_HARD_EXAMPLES = [
    {"text": "The battery life is great, but the plastic quality feels cheap.", "expected": [("battery life", "POSITIVE"), ("plastic quality", "NEGATIVE")]},
    {"text": "Fast charging works well, though the screen brightness is disappointing.", "expected": [("fast charging", "POSITIVE"), ("screen brightness", "NEGATIVE")]},
    {"text": "Delivery was delayed by a week and customer support never replied.", "expected": [("delivery", "NEGATIVE"), ("customer support", "NEGATIVE")]},
    {"text": "The product arrived yesterday.", "expected": []},
    {"text": "I love the build quality, camera, and audio, yet the price is too high.", "expected": [("build quality", "POSITIVE"), ("camera", "POSITIVE"), ("audio", "POSITIVE"), ("price", "NEGATIVE")]},
    {"text": "The new update fixed the crash bug, although startup is still slow.", "expected": [("update", "POSITIVE"), ("startup", "NEGATIVE")]},
    {"text": "The laptop is not bad, and the keyboard is surprisingly comfortable.", "expected": [("keyboard", "POSITIVE")]},
    {"text": "Sound quality is crisp, however Bluetooth connectivity drops constantly.", "expected": [("sound quality", "POSITIVE"), ("bluetooth connectivity", "NEGATIVE")]},
]


@torch.no_grad()
def raw_ate_spans(svc: ABSAService, text: str) -> List[Tuple[str, int, int]]:
    enc = svc.ate_tokenizer(text, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=256)
    offsets = enc["offset_mapping"][0].numpy()
    logits = svc.ate_model(input_ids=enc["input_ids"].to(svc.device), attention_mask=enc["attention_mask"].to(svc.device)).logits
    preds = torch.argmax(logits, dim=2)[0].cpu().numpy()

    raw_spans: List[Tuple[int, int]] = []
    cs = ce = None
    for p, (s, e) in zip(preds, offsets):
        if s == e:
            continue
        lbl = svc.ate_model.config.id2label[p]
        if lbl.startswith("B-ASP"):
            if cs is not None and ce is not None:
                raw_spans.append((cs, ce))
            cs, ce = int(s), int(e)
        elif lbl.startswith("I-ASP") and cs is not None:
            ce = int(e)
        else:
            if cs is not None and ce is not None:
                raw_spans.append((cs, ce))
                cs = ce = None
    if cs is not None and ce is not None:
        raw_spans.append((cs, ce))

    out = []
    for s, e in raw_spans:
        sub = text[s:e].strip(" \t\n\r,.-!?:;\"'()[]{}")
        if sub and len(sub) > 1:
            lead = text[s:e].find(sub)
            rs = s + lead
            out.append((sub, rs, rs + len(sub)))
    return out


def extract_strategy_b(svc: ABSAService, text: str) -> List[Tuple[str, int, int]]:
    """Pure Neural ATE + minimal determiner/junk cleanup (no eval_chunks injection, no chunk expansion)."""
    spans = raw_ate_spans(svc, text)
    out = []
    seen = set()
    for term, s, e in spans:
        tl = term.lower()
        if tl in JUNK_PRONOUNS or tl in GENERIC_NON_ASPECTS or tl in TIME_UNITS:
            continue
        if (tl, s, e) not in seen:
            seen.add((tl, s, e))
            out.append((term, s, e))
    return out


def extract_strategy_c(svc: ABSAService, text: str) -> List[Tuple[str, int, int]]:
    """Neural ATE + compound/essential-modifier rescue via spaCy dependency tree (no arbitrary eval_chunks)."""
    spans = extract_strategy_b(svc, text)
    if svc.nlp is None or not spans:
        return spans
    doc = svc.nlp(text)
    out = []
    seen = set()
    for term, s, e in spans:
        span_doc = doc.char_span(s, e, alignment_mode="expand")
        if span_doc is not None and len(span_doc) >= 1:
            # Rescue immediate left compound/essential domain modifier (e.g. 'fast' in 'fast charging')
            first_tok = span_doc[0]
            if first_tok.i > 0:
                prev = doc[first_tok.i - 1]
                if prev.head == first_tok and prev.dep_ == "compound":
                    s = prev.idx
                    term = text[s:e].strip()
        tl = term.lower()
        if tl not in JUNK_PRONOUNS and tl not in GENERIC_NON_ASPECTS and tl not in TIME_UNITS:
            if (tl, s, e) not in seen:
                seen.add((tl, s, e))
                out.append((term, s, e))
    return out


def eval_ate_strategy(svc: ABSAService, samples: List[Any], fn: Any) -> Dict[str, Any]:
    tp = fp = fn_cnt = 0
    for sample in samples:
        pred_terms = {t.lower() for t, _, _ in fn(sample.text)}
        gt_terms = {a.term.lower() for a in sample.aspects}
        tp += len(pred_terms & gt_terms)
        fp += len(pred_terms - gt_terms)
        fn_cnt += len(gt_terms - pred_terms)
    p = round(tp / max(tp + fp, 1), 4)
    r = round(tp / max(tp + fn_cnt, 1), 4)
    f1 = round(2 * p * r / max(p + r, 1e-9), 4)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn_cnt}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    loader = ABSADatasetLoader("data/mams")
    test_samples = loader.parse_xml(os.path.join("data/mams", "test.xml"))
    svc = ABSAService()

    res_a = eval_ate_strategy(svc, test_samples, svc._extract_aspect_spans)
    res_b = eval_ate_strategy(svc, test_samples, lambda t: extract_strategy_b(svc, t))
    res_c = eval_ate_strategy(svc, test_samples, lambda t: extract_strategy_c(svc, t))

    print("MAMS Test ATE Strategy A (Current):", res_a, flush=True)
    print("MAMS Test ATE Strategy B (Pure Neural ATE):", res_b, flush=True)
    print("MAMS Test ATE Strategy C (Neural + Compound Rescue):", res_c, flush=True)

    # Hard examples comparison
    hard_out = []
    for ex in ABSA_HARD_EXAMPLES:
        pred_a = [(t, svc._classify_aspect_sentiment(t, ex["text"])[0]) for t, _, _ in svc._extract_aspect_spans(ex["text"])]
        pred_b = [(t, svc._classify_aspect_sentiment(t, ex["text"])[0]) for t, _, _ in extract_strategy_b(svc, ex["text"])]
        hard_out.append({"text": ex["text"], "expected": ex["expected"], "strategy_a": pred_a, "strategy_b": pred_b})

    out = {"mams_ate": {"strategy_a_current": res_a, "strategy_b_pure_neural": res_b, "strategy_c_compound_rescue": res_c}, "hard_examples": hard_out}
    (OUT_DIR / "phase3_absa_ate_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
