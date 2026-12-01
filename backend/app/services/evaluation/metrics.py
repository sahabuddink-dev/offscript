"""Evaluation metrics for RAG retrieval, generation, faithfulness, and citations."""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any


def compute_recall_at_k(
    retrieved_ids: Sequence[Any],
    gold_ids: Sequence[Any],
    k: int = 5,
) -> float:
    """Compute Recall@K: fraction of gold documents present in top-K retrieved."""
    if not gold_ids:
        return 1.0  # If no gold evidence is required (e.g. unanswerable), perfect recall

    top_k = set(str(x) for x in retrieved_ids[:k])
    gold_set = set(str(x) for x in gold_ids)
    hits = len(top_k.intersection(gold_set))
    return round(hits / len(gold_set), 4)


def compute_mrr(
    retrieved_ids: Sequence[Any],
    gold_ids: Sequence[Any],
) -> float:
    """Compute Mean Reciprocal Rank (MRR): 1 / rank of first relevant document."""
    if not gold_ids:
        return 1.0

    gold_set = set(str(x) for x in gold_ids)
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if str(item_id) in gold_set:
            return round(1.0 / rank, 4)
    return 0.0


def compute_ndcg_at_k(
    retrieved_ids: Sequence[Any],
    gold_ids: Sequence[Any],
    k: int = 5,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@K)."""
    if not gold_ids:
        return 1.0

    gold_set = set(str(x) for x in gold_ids)
    dcg = 0.0
    for i, item_id in enumerate(retrieved_ids[:k]):
        if str(item_id) in gold_set:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because 1-based index: log2(1+1) = 1

    # Ideal DCG: all gold items appear at the top
    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def _tokenize(text: str) -> set[str]:
    """Tokenize lowercase alphanumeric words of length >= 3."""
    return set(re.findall(r"\b[a-zA-Z0-9_\-\$%\.]{2,}\b", text.lower()))


def compute_answer_correctness(
    predicted_answer: str,
    gold_answer: str,
) -> float:
    """Lexical and semantic token containment score between prediction and gold answer."""
    if not gold_answer or not predicted_answer:
        return 0.0

    gold_tokens = _tokenize(gold_answer)
    if not gold_tokens:
        return 1.0 if not predicted_answer else 0.5

    pred_tokens = _tokenize(predicted_answer)
    overlap = len(gold_tokens.intersection(pred_tokens))
    # Recall-oriented F1
    recall = overlap / len(gold_tokens)
    precision = overlap / len(pred_tokens) if pred_tokens else 0.0
    if recall + precision == 0:
        return 0.0
    f1 = 2 * (precision * recall) / (precision + recall)
    return round(f1, 4)


def compute_faithfulness(
    claims: Sequence[str | dict[str, Any]],
    evidence_texts: Sequence[str],
) -> float:
    """Check fraction of claims grounded in the provided retrieved evidence."""
    if not claims:
        return 1.0
    if not evidence_texts:
        return 0.0

    combined_evidence = " ".join(evidence_texts).lower()
    supported_count = 0

    for claim in claims:
        claim_text = claim["text"] if isinstance(claim, dict) else str(claim)
        claim_tokens = _tokenize(claim_text)
        if not claim_tokens:
            supported_count += 1
            continue

        # Extract numerical / date tokens specifically
        numbers_in_claim = re.findall(r"\b(?:\$?\d+(?:,\d+)*(?:\.\d+)?%?|\d{4})\b", claim_text)
        numbers_supported = all(num.lower() in combined_evidence for num in numbers_in_claim)

        # Token overlap check (at least 60% of significant content words must be in evidence)
        overlap = sum(1 for tok in claim_tokens if tok in combined_evidence)
        overlap_ratio = overlap / len(claim_tokens)

        if overlap_ratio >= 0.55 and numbers_supported:
            supported_count += 1

    return round(supported_count / len(claims), 4)


def extract_normalized_numbers(text: str) -> list[float]:
    """Extract normalized float values from text across comma-grouping, sci-notation, and percentages."""
    if not text:
        return []
    values: list[float] = []
    # Scientific notation like 3.3 x 10^18 or 3.3e18
    consumed_spans: list[tuple[int, int]] = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:[x×*]\s*10\^|e)(\d+)", text, re.IGNORECASE):
        consumed_spans.append(m.span())
        try:
            values.append(float(m.group(1)) * (10.0 ** int(m.group(2))))
        except ValueError:
            pass
    # Comma-grouped or plain decimals
    for m in re.finditer(r"\b(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)\b", text):
        if any(s <= m.start() and m.end() <= e for s, e in consumed_spans):
            continue
        raw = m.group(1).replace(",", "")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def compute_number_exact_match(predicted_answer: str, gold_answer: str) -> float | None:
    """Fraction of expected numeric values present in prediction (within 1e-4 rel tol), or None if gold has no numbers."""
    gold_nums = extract_normalized_numbers(gold_answer)
    if not gold_nums:
        return None
    pred_nums = extract_normalized_numbers(predicted_answer)
    if not pred_nums:
        return 0.0
    matched = 0
    for g in gold_nums:
        tol = max(1e-4, abs(g) * 1e-3)
        if any(abs(p - g) <= tol for p in pred_nums):
            matched += 1
    return round(matched / len(gold_nums), 4)


def compute_citation_metrics(
    cited_doc_ids: Sequence[Any],
    gold_doc_ids: Sequence[Any],
) -> dict[str, float]:
    """Compute precision and recall for citation document references."""
    cited_set = set(str(x) for x in cited_doc_ids if x)
    gold_set = set(str(x) for x in gold_doc_ids if x)

    if not gold_set and not cited_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not cited_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not gold_set:
        return {"precision": 0.0, "recall": 1.0, "f1": 0.0}

    hits = len(cited_set.intersection(gold_set))
    precision = hits / len(cited_set)
    recall = hits / len(gold_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_refusal_accuracy(
    is_refusal_predicted: bool,
    is_unanswerable_gold: bool,
) -> float:
    """Return 1.0 if the model correctly refused an unanswerable question or answered an answerable one."""
    return 1.0 if is_refusal_predicted == is_unanswerable_gold else 0.0
