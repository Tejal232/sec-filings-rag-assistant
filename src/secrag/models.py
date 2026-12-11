"""Shared typed records for the whole pipeline.

WORKING CODE: plain dataclasses used as the contract between stages so modules
can be built and tested independently. `Chunk.chunk_id` is content-hashed,
making incremental re-indexing idempotent (documented in architecture.md).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Chunk:
    """One retrieval unit: normalized text plus provenance metadata."""

    doc_id: str          # e.g. "0000320193-24-000126" (accession)
    chunk_index: int     # ordinal within the document
    text: str
    form: str = ""       # 10-K / 10-Q / 8-K / TRANSCRIPT
    cik: str = ""
    filing_date: str = ""
    item: str = ""       # e.g. "Item 7. Management's Discussion..."
    page_hint: int | None = None

    @property
    def chunk_id(self) -> str:
        h = hashlib.sha1(self.text.encode("utf-8")).hexdigest()[:12]  # noqa: S324
        return f"{self.doc_id}#{self.chunk_index}#{h}"


@dataclass
class Retrieved:
    """A chunk with scores from one or more retrieval stages."""

    chunk: Chunk
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None

    @property
    def label(self) -> str:
        """Citation label used in prompts, e.g. [c3]."""
        return f"[c{getattr(self, '_label_index', 0)}]"


@dataclass
class Citation:
    marker: str              # "[c2]"
    doc_id: str
    chunk_id: str
    form: str
    item: str
    quote: str               # first ~200 chars of the chunk, for UI display
    url: str = ""            # EDGAR archive link when known


GroundingVerdict = Literal["pass", "needs_review", "abstain"]


@dataclass
class GroundedAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    verdict: GroundingVerdict = "abstain"
    reasons: list[str] = field(default_factory=list)   # failed checks, for logs
    trace_id: str = ""
    degraded: bool = False


@dataclass
class EvalCase:
    """One row of data/eval/*.jsonl (schema in docs/evaluation-plan.md)."""

    case_id: str
    question: str
    intent: str
    gold_chunk_ids: list[str] = field(default_factory=list)
    gold_doc_ids: list[str] = field(default_factory=list)
    gold_answer: str = ""
    answerable: bool = True
    gold_figures: list[str] = field(default_factory=list)
