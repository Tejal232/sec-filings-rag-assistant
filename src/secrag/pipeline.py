"""End-to-end pipeline wiring shared by the API and the eval harness.

WORKING CODE: RagPipeline composes retriever -> reranker -> generator ->
FaithfulnessGate with lazy construction from Settings; when the on-disk index
is absent it reports `ready=False` instead of crashing (the API maps that to
503, per architecture.md failure section).

IMPLEMENT (Week 2-3):
- build(): load BM25Index + dense index + chunks from INDEX_DIR, construct
  BgeM3Embedder and CrossEncoderReranker (ml extras).
- ask(): attach trace_id, per-stage latency measurements for the p50/p95
  histograms; log abstentions for weekly review.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .generation.generator import EchoGenerator, Generator
from .grounding.faithfulness import FaithfulnessGate
from .models import GroundedAnswer, Retrieved
from .rerank.reranker import NoopReranker, Reranker


@dataclass
class Pipeline:
    settings: Settings
    retriever: object | None = None          # retrieval.hybrid.HybridRetriever
    embedder: object | None = None           # embedding.embedder.Embedder
    reranker: Reranker = field(default_factory=NoopReranker)
    generator: Generator = field(default_factory=EchoGenerator)
    gate: FaithfulnessGate = field(init=False)

    def __post_init__(self) -> None:
        self.gate = FaithfulnessGate(self.settings.faithfulness_threshold)

    @property
    def index_dir(self) -> Path:
        return self.settings.index_dir

    @property
    def ready(self) -> bool:
        """True when both index artifacts exist on disk."""
        return (self.index_dir / "bm25.pkl").exists() and (
            self.index_dir / "dense.npy"
        ).exists() and self.retriever is not None

    @classmethod
    def from_settings(cls, settings: Settings) -> "Pipeline":
        """WORKING GLUE: returns an unready pipeline (API answers 503 with
        index_status). IMPLEMENT (Week 2): when `ready`, load indexes,
        embedder, cross-encoder; degrade to NoopReranker on reranker load
        failure and set degraded=True."""
        return cls(settings=settings)

    def retrieve(self, question: str) -> list[Retrieved]:
        """Recall + precision stages (for /v1/search and eval retrieval mode)."""
        if self.retriever is None or self.embedder is None:
            raise RuntimeError("index not built; run `secrag ingest`")
        candidates = self.retriever.retrieve(  # type: ignore[attr-defined]
            question, self.embedder, k=self.settings.retrieve_k
        )
        top = self.reranker.rerank(question, candidates, top_n=self.settings.rerank_top_n)
        for i, r in enumerate(top, start=1):  # citation labels are positional
            setattr(r, "_label_index", i)
        return top

    def ask(self, question: str) -> GroundedAnswer:
        t0 = time.perf_counter()
        evidence = self.retrieve(question)
        if not evidence:
            return GroundedAnswer(
                answer="I could not find relevant passages in the indexed filings.",
                verdict="abstain", reasons=["empty retrieval"],
                trace_id=uuid.uuid4().hex[:8],
            )
        raw = self.generator.generate(question, evidence)
        result = self.gate.check(raw, evidence)
        return GroundedAnswer(
            answer=raw if result.verdict == "pass" else
            "Insufficient verified evidence to answer confidently; "
            "review the cited passages below.",
            citations=_citations(evidence, raw),
            verdict=result.verdict,
            reasons=result.reasons + [f"retrieval+gate latency {time.perf_counter() - t0:.2f}s"],
            trace_id=uuid.uuid4().hex[:8],
        )


def _citations(evidence: list[Retrieved], answer: str) -> list:
    from .grounding.citation import parse_markers

    citations, _ = parse_markers(answer, evidence)
    return citations
