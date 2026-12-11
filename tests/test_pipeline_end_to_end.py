"""End-to-end pipeline wiring with model-free stand-ins (HashEmbedder,
EchoGenerator, NoopReranker): proves stage contracts line up before week 2."""

from __future__ import annotations

import numpy as np
import pytest

from secrag.config import Settings
from secrag.embedding.embedder import HashEmbedder
from secrag.generation.generator import EchoGenerator
from secrag.models import Chunk, Retrieved
from secrag.pipeline import Pipeline
from secrag.retrieval.dense import NumpyDenseIndex
from secrag.retrieval.hybrid import HybridRetriever


class _StubSparse:
    def __init__(self, chunks):
        self.chunks = chunks

    def query(self, q, k=100):
        toks = q.lower().split()
        scored = sorted(
            ((c, sum(t in c.text.lower() for t in toks)) for c in self.chunks),
            key=lambda x: x[1], reverse=True,
        )
        return [(c, s) for c, s in scored[:k] if s > 0]


@pytest.fixture()
def pipeline(tmp_path):
    chunks = [
        Chunk(doc_id="d1", chunk_index=0, text="Net sales were $123,456 million.",
              form="10-K", cik="0000000001", item="Item 7"),
        Chunk(doc_id="d2", chunk_index=0, text="Interest rate risk on debt of $3,210 million.",
              form="10-K", cik="0000000001", item="Item 7A"),
    ]
    emb = HashEmbedder(dim=256)
    dense = NumpyDenseIndex()
    dense.build(chunks, emb.encode_documents([c.text for c in chunks]))
    p = Pipeline(
        settings=Settings(index_dir=tmp_path, faithfulness_threshold=0.5),
        retriever=HybridRetriever(sparse=_StubSparse(chunks), dense=dense),
        embedder=emb,
        generator=EchoGenerator(),
    )
    return p


def test_retrieve_assigns_positional_citation_labels(pipeline):
    top = pipeline.retrieve("net sales")
    assert top, "stub retriever should find sales chunk"
    labels = [getattr(r, "_label_index") for r in top]
    assert labels == list(range(1, len(top) + 1))


def test_ask_returns_groundable_answer_via_echo(pipeline):
    result = pipeline.ask("net sales million")
    # EchoGenerator cites every supplied chunk; gate must validate markers
    assert result.verdict in {"pass", "needs_review", "abstain"}
    assert result.trace_id
    assert all(c.marker.startswith("[c") for c in result.citations)


def test_ask_abstains_when_nothing_matches(pipeline):
    result = pipeline.ask("zylophone banjo quantum flux")
    assert result.verdict == "abstain"
    assert result.reasons


def test_pipeline_not_ready_without_index_files(tmp_path):
    p = Pipeline.from_settings(Settings(index_dir=tmp_path / "nope"))
    assert p.ready is False


def test_retrieve_raises_without_retriever(tmp_path):
    p = Pipeline(settings=Settings(index_dir=tmp_path))
    with pytest.raises(RuntimeError):
        p.retrieve("anything")
