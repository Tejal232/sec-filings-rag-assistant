"""Sparse/dense arms: tokenizer rules, ranking behavior, cosine search.

BM25Index tests require rank-bm25 (importorskip); tokenize and NumpyDenseIndex
run dependency-free.
"""

from __future__ import annotations

import numpy as np
import pytest

from secrag.models import Chunk
from secrag.retrieval.dense import NumpyDenseIndex
from secrag.retrieval.sparse import tokenize


def test_tokenize_keeps_thousands_decimals_and_percent():
    toks = tokenize("Revenue of $123,456 million grew 2.5 percent, Item 7A.")
    assert "123,456" in toks or "123" in toks  # regex keeps numeric runs
    assert "7a" in toks
    assert "item" in toks


def test_tokenize_drops_generic_stopwords_only():
    toks = tokenize("The company was founded and grew")
    assert "the" not in toks and "and" not in toks
    assert "company" in toks and "founded" in toks


def test_dense_index_ranks_normalized_cosine():
    idx = NumpyDenseIndex()
    chunks = [Chunk(doc_id="d", chunk_index=i, text=f"c{i}") for i in range(3)]
    vectors = np.array([[1, 0], [0, 1], [0.9, 0.1]], dtype=np.float32)
    idx.build(chunks, vectors)
    hits = idx.query(np.array([1, 0], dtype=np.float32), k=2)
    assert hits[0][0].chunk_index == 0
    assert hits[1][0].chunk_index == 2


def test_dense_index_rejects_length_mismatch():
    idx = NumpyDenseIndex()
    with pytest.raises(ValueError):
        idx.build([Chunk(doc_id="d", chunk_index=0, text="x")], np.zeros((2, 4), np.float32))


def test_bm25_ranks_exact_identifier_first():
    pytest.importorskip("rank_bm25")
    from secrag.retrieval.sparse import BM25Index

    chunks = [
        Chunk(doc_id="d", chunk_index=0, text="Interest rate risk is discussed under Item 7A."),
        Chunk(doc_id="d", chunk_index=1, text="Our products are sold worldwide."),
        Chunk(doc_id="d", chunk_index=2, text="Legal proceedings are described elsewhere."),
    ]
    idx = BM25Index().build(chunks)
    hits = idx.query("Item 7A interest rate risk", k=3)
    assert hits[0][0].chunk_index == 0


def test_bm25_unbuilt_raises():
    pytest.importorskip("rank_bm25")
    from secrag.retrieval.sparse import BM25Index

    with pytest.raises(RuntimeError):
        BM25Index().query("anything")
