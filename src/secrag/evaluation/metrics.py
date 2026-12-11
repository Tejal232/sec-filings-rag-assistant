"""Retrieval metrics.

WORKING CODE: pure-Python implementations with graded-relevance nDCG; unit
tests assert known-value behavior. These are the metrics the CI regression
gate compares against `data/eval/baseline.json`.
"""

from __future__ import annotations

import math

from ..models import EvalCase


def recall_at_k(case: EvalCase, ranked_ids: list[str], k: int) -> float:
    """1.0 if any gold chunk appears in top-k (case-level hit rate), matching
    how FinanceBench-style evidence sets are scored. Coverage variant below
    for multi-gold cases."""
    if not case.gold_chunk_ids:
        return float("nan")
    hits = sum(1 for g in case.gold_chunk_ids if g in ranked_ids[:k])
    return 1.0 if hits else 0.0


def recall_coverage_at_k(case: EvalCase, ranked_ids: list[str], k: int) -> float:
    """Fraction of gold chunks present in top-k."""
    if not case.gold_chunk_ids:
        return float("nan")
    hits = sum(1 for g in case.gold_chunk_ids if g in ranked_ids[:k])
    return hits / len(case.gold_chunk_ids)


def precision_at_k(case: EvalCase, ranked_ids: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r in set(case.gold_chunk_ids)) / len(top)


def mrr_at_k(case: EvalCase, ranked_ids: list[str], k: int = 10) -> float:
    for i, rid in enumerate(ranked_ids[:k], start=1):
        if rid in set(case.gold_chunk_ids):
            return 1.0 / i
    return 0.0


def ndcg_at_k(case: EvalCase, ranked_ids: list[str], k: int = 10,
              partial_ids: list[str] | None = None) -> float:
    """Graded gains: gold=2, partial (same doc, adjacent section)=1.
    partial_ids is optional per-case context supplied by the harness."""
    partial = set(partial_ids or [])
    gold = set(case.gold_chunk_ids)
    rel = [2 if r in gold else 1 if r in partial else 0 for r in ranked_ids[:k]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(rel))
    ideal = sorted([2] * len(gold) + [1] * len(partial), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def abstention_flags(case: EvalCase, verdict_is_abstain: bool) -> dict[str, bool]:
    """Correct-abstention / wrong-abstention bookkeeping for the probe set."""
    if not case.answerable:
        return {"correct_abstain": verdict_is_abstain, "wrong_answer": not verdict_is_abstain}
    return {"wrong_abstain": verdict_is_abstain, "correct_answer": not verdict_is_abstain}
