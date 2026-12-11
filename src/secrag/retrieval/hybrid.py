"""Hybrid retrieval: Reciprocal Rank Fusion + orchestrator.

WORKING CODE: `reciprocal_rank_fusion` is pure Python and unit-tested;
`HybridRetriever` wires the sparse and dense arms behind one interface.

IMPLEMENT (Week 2):
- Weighted RRF variants as an ablation (w_dense/w_sparse per README model
  section); score-normalized fusion as a comparison point.
- Query-side plumbing: pass Settings.retrieve_k through; instrument per-arm
  latency into the response trace for the p50/p95 histograms.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..models import Chunk, Retrieved
from .dense import NumpyDenseIndex
from .sparse import BM25Index


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Chunk]],
    k: int = 60,
) -> list[tuple[Chunk, float]]:
    """Fuse 1-indexed ranked lists: score(d) = sum 1/(k + rank_i(d)).

    RRF chosen over score interpolation because dense cosine and BM25 scores
    are not comparable; reference: Bruch et al. 2022 analysis of fusion in
    lexical+semantic search (arXiv:2202.06205).
    """
    fused: dict[str, tuple[Chunk, float]] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            chunk_id, score = fused.get(chunk.chunk_id, (chunk, 0.0))
            fused[chunk.chunk_id] = (chunk_id, score + 1.0 / (k + rank))
    return sorted(fused.values(), key=lambda t: t[1], reverse=True)


class HybridRetriever:
    """Two recall-stage arms -> RRF. Rerank lives in secrag.rerank."""

    def __init__(self, sparse: BM25Index, dense: NumpyDenseIndex, rrf_k: int = 60) -> None:
        self.sparse = sparse
        self.dense = dense
        self.rrf_k = rrf_k

    def retrieve(self, question: str, embedder: object, k: int = 100) -> list[Retrieved]:
        """embedder is duck-typed (embedding.embedder.Embedder) to keep this
        module import-clean in CI without torch."""
        dense_vec = embedder.encode_queries([question])[0]  # type: ignore[attr-defined]
        sparse_hits = self.sparse.query(question, k=k)
        dense_hits = self.dense.query(dense_vec, k=k)
        fused = reciprocal_rank_fusion(
            [[c for c, _ in sparse_hits], [c for c, _ in dense_hits]], k=self.rrf_k
        )[:k]
        sparse_pos = {c.chunk_id: i + 1 for i, (c, _) in enumerate(sparse_hits)}
        dense_pos = {c.chunk_id: i + 1 for i, (c, _) in enumerate(dense_hits)}
        return [
            Retrieved(chunk=c, fused_score=s,
                      sparse_rank=sparse_pos.get(c.chunk_id),
                      dense_rank=dense_pos.get(c.chunk_id))
            for c, s in fused
        ]
