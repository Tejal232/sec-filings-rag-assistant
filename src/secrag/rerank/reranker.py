"""Precision stage: cross-encoder reranking.

WORKING CODE: interface + chunk-windowing helper (`context_window`) that picks
the sentence containing the best query-token overlap and expands around it —
cheap and effective for truncating 380-word chunks to the reranker's window.

IMPLEMENT (Week 3):
- CrossEncoderReranker using SentenceTransformerCrossEncoder
  ("BAAI/bge-reranker-v2-m3", lazy import); batch-score (query, text) pairs and
  return top_n re-sorted. Target latency: <=2 s CPU for 100 pairs (TARGET).
- Degradation: if the model fails to load at startup, the API serves
  `degraded=true` with fused-order only (README risks section).
"""

from __future__ import annotations

from typing import Protocol

from ..models import Retrieved
from ..retrieval.sparse import tokenize


class Reranker(Protocol):
    def rerank(self, question: str, candidates: list[Retrieved], top_n: int = 6) -> list[Retrieved]: ...


class NoopReranker:
    """WORKING CODE: pass-through that assigns rerank_score from fused_score;
    used by tests and as the documented degraded mode."""

    def rerank(self, question: str, candidates: list[Retrieved], top_n: int = 6) -> list[Retrieved]:
        for r in candidates:
            r.rerank_score = r.fused_score
        return candidates[:top_n]


def context_window(question: str, text: str, max_words: int = 128) -> str:
    """WORKING CODE: window selection for rerank/generation truncation.

    Score each sentence by unique query-token overlap; expand from the best
    sentence outward until max_words is reached. Guarantees the returned span
    is contiguous (no stitched-together evidence) — stitching would break the
    citation quote contract.
    """
    q_tokens = set(tokenize(question))
    sentences = text.split(". ")
    if not sentences:
        return text[: max_words * 8]
    scored = sorted(
        (len(q_tokens & set(tokenize(s))), i) for i, s in enumerate(sentences)
    )
    best = scored[-1][1]
    lo = hi = best
    total = len(sentences[best].split())
    while hi + 1 < len(sentences) or lo > 0:
        nxt_hi = hi + 1 if hi + 1 < len(sentences) else None
        nxt_lo = lo - 1 if lo > 0 else None
        # prefer extending forward (financial prose explains left-to-right)
        pick = nxt_hi if nxt_hi is not None else nxt_lo
        assert pick is not None
        add = len(sentences[pick].split())
        if total + add > max_words:
            break
        total += add
        if pick == nxt_hi:
            hi = pick
        else:
            lo = pick
    return ". ".join(sentences[lo : hi + 1])
