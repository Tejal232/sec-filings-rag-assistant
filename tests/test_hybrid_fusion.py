"""RRF fusion and hybrid orchestration behavior (model-free)."""

from __future__ import annotations

from secrag.models import Chunk
from secrag.retrieval.hybrid import reciprocal_rank_fusion


def _c(i: int) -> Chunk:
    return Chunk(doc_id="d", chunk_index=i, text=f"passage {i}")


def test_doc_in_both_lists_outranks_doc_in_one():
    a, b, x = _c(1), _c(2), _c(3)
    fused = reciprocal_rank_fusion([[a, b], [a, x]], k=60)
    assert fused[0][0] == a          # rank 1 in both arms wins
    # b and x both appear once at rank 2 -> equal score; assert set, not order
    assert {fused[1][0].chunk_id, fused[2][0].chunk_id} == {b.chunk_id, x.chunk_id}
    scores = {c.chunk_id: s for c, s in fused}
    assert scores[a.chunk_id] > scores[b.chunk_id] > 0
    assert scores[a.chunk_id] > scores[x.chunk_id]


def test_scores_follow_reciprocal_formula():
    a = _c(1)
    fused = reciprocal_rank_fusion([[a]], k=60)
    assert fused[0][1] == 1 / 61  # rank 1, k=60


def test_empty_lists_produce_no_results():
    assert reciprocal_rank_fusion([[], []], k=60) == []


def test_duplicate_within_same_list_yields_single_entry():
    a = _c(1)
    fused = reciprocal_rank_fusion([[a, a]], k=60)
    # one entry per doc_id; both occurrences contribute to its score
    assert len(fused) == 1
    assert fused[0][1] == 1 / 61 + 1 / 62
