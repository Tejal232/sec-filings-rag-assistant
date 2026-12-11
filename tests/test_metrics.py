"""Metric math with hand-computed expected values (no numpy needed)."""

from __future__ import annotations

import pytest

from secrag.evaluation.metrics import (
    abstention_flags,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    recall_coverage_at_k,
)
from secrag.models import EvalCase


@pytest.fixture()
def case() -> EvalCase:
    return EvalCase(case_id="q1", question="?", intent="numeric",
                    gold_chunk_ids=["d#2#x", "d#5#y"])


def test_recall_hits_when_any_gold_in_topk(case):
    assert recall_at_k(case, ["a", "d#2#x", "b"], k=3) == 1.0
    assert recall_at_k(case, ["a", "b", "c"], k=3) == 0.0
    assert recall_at_k(case, ["d#2#x", "a", "b"], k=1) == 1.0
    assert recall_at_k(case, ["a", "d#2#x", "b"], k=1) == 0.0  # outside cutoff


def test_recall_coverage_counts_all_golds(case):
    assert recall_coverage_at_k(case, ["d#2#x", "z", "d#5#y"], k=3) == 1.0
    assert recall_coverage_at_k(case, ["d#2#x", "z", "w"], k=3) == 0.5


def test_mrr_uses_first_hit_rank(case):
    assert mrr_at_k(case, ["a", "d#5#y", "d#2#x"], k=10) == pytest.approx(1 / 2)
    assert mrr_at_k(case, ["a", "b"], k=10) == 0.0
    assert mrr_at_k(case, ["a", "d#5#y"], k=1) == 0.0  # hit beyond cutoff


def test_ndcg_perfect_ranking_is_one(case):
    assert ndcg_at_k(case, ["d#2#x", "d#5#y", "a"], k=3) == pytest.approx(1.0)


def test_ndcg_penalizes_late_relevant(case):
    perfect = ndcg_at_k(case, ["d#2#x", "d#5#y", "a"], k=3)
    late = ndcg_at_k(case, ["a", "d#2#x", "d#5#y"], k=3)
    assert late < perfect


def test_ndcg_with_partial_relevance(case):
    score = ndcg_at_k(case, ["p#1", "d#2#x"], k=2, partial_ids=["p#1"])
    assert 0.0 < score < 1.0


def test_precision_at_k(case):
    assert precision_at_k(case, ["d#2#x", "a", "b", "d#5#y"], k=4) == 0.5
    with pytest.raises(ValueError):
        precision_at_k(case, ["a"], k=0)


def test_abstention_flags_symmetry(case):
    unanswerable = EvalCase(case_id="u", question="?", intent="unanswerable",
                            answerable=False)
    assert abstention_flags(unanswerable, verdict_is_abstain=True)["correct_abstain"] is True
    assert abstention_flags(unanswerable, verdict_is_abstain=False)["wrong_answer"] is True
    assert abstention_flags(case, verdict_is_abstain=True)["wrong_abstain"] is True
