"""FastAPI app factory.

WORKING CODE: `create_app(settings=None, pipeline=None)` builds the service:
- GET /health: 200 with index status + stage config (dependency-free, so CI
  and container healthchecks pass before models exist).
- POST /v1/search: retrieval debug (503 until index is built).
- POST /v1/ask: full grounded answer (503 until index is built).
The pipeline is injectable for tests; production wiring happens in
secrag.pipeline.Pipeline.from_settings.

IMPLEMENT (Week 4): API key auth middleware (pre-prod gap, documented in
architecture.md), request trace-id propagation to logs, /metrics endpoint
feeding the latency histograms.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import Settings, load_settings
from ..pipeline import Pipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    verdict: str
    reasons: list[str]
    citations: list[dict[str, str]]
    trace_id: str
    degraded: bool = False


def _index_status(settings: Settings) -> dict[str, str]:
    return {
        "error": "index_not_built",
        "hint": f"run `python -m secrag.cli ingest` (expects artifacts in {settings.index_dir})",
    }


def create_app(
    settings: Settings | None = None,
    pipeline: Pipeline | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    app = FastAPI(
        title="SEC Filings RAG Assistant",
        version="0.1.0",
        description="Hybrid retrieval + grounded generation over EDGAR filings",
    )
    app.state.settings = settings
    app.state.pipeline = pipeline or Pipeline.from_settings(settings)

    @app.get("/health")
    def health() -> dict[str, Any]:
        p: Pipeline = app.state.pipeline
        return {
            "status": "ok",
            "index_ready": p.ready,
            "index_dir": str(settings.index_dir),
            "retrieval": {
                "retrieve_k": settings.retrieve_k,
                "rerank_top_n": settings.rerank_top_n,
                "dense_model": settings.dense_model,
                "rerank_model": settings.rerank_model,
            },
            "generation": {"base_url": settings.llm_base_url, "model": settings.llm_model},
        }

    @app.post("/v1/search")
    def search(body: AskRequest) -> list[dict[str, Any]]:
        p: Pipeline = app.state.pipeline
        if not p.ready:
            raise HTTPException(503, detail=_index_status(settings))
        hits = p.retrieve(body.question)
        return [
            {
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "form": h.chunk.form,
                "item": h.chunk.item,
                "fused_score": round(h.fused_score, 5),
                "rerank_score": h.rerank_score,
                "snippet": h.chunk.text[:240],
            }
            for h in hits
        ]

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(body: AskRequest) -> AskResponse:
        p: Pipeline = app.state.pipeline
        if not p.ready:
            raise HTTPException(503, detail=_index_status(settings))
        result = p.ask(body.question)
        return AskResponse(
            answer=result.answer,
            verdict=result.verdict,
            reasons=result.reasons,
            citations=[asdict(c) for c in result.citations],
            trace_id=result.trace_id,
        )

    return app
