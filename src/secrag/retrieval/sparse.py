"""Sparse retrieval: Okapi BM25.

WORKING CODE: tokenizer tuned for financial text (keeps decimals, percents,
and identifiers like "Item 7A" / "ASC 606" together) plus a small in-process
BM25Index over rank-bm25 with pickle persistence. Production-scale replacement
path: OpenSearch/Lucene (documented in README, Deployment design).

IMPLEMENT (Week 3): field weighting — boost `item`/title tokens; index
synonym expansions for common GAAP tag aliases via XBRL labels.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from ..models import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*(?:%)?")

# Minimal stoplist; deliberately tiny — in filings, "all", "not", "may" carry
# legal meaning and aggressive stoplists hurt risk-factor retrieval.
_STOPWORDS = frozenset("the a an of and or to in for on with by is are was were be".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens; '7A.' -> ['7a']; '12.5%' -> ['12.5%']."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Build once, query many; persisted as a pickle next to the FAISS index."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._index = None  # rank_bm25.BM25Okapi, lazy import

    def build(self, chunks: list[Chunk]) -> "BM25Index":
        from rank_bm25 import BM25Okapi  # lazy: keeps CI import-free of deps

        self.chunks = list(chunks)
        corpus = [tokenize(c.text) for c in chunks]
        # empty docs break BM25Okapi; index them as one neutral token
        self._index = BM25Okapi(
            [toks if toks else ["<empty>"] for toks in corpus], k1=self.k1, b=self.b
        )
        return self

    def query(self, question: str, k: int = 100) -> list[tuple[Chunk, float]]:
        if self._index is None:
            raise RuntimeError("BM25Index.build() not called; run `secrag ingest` first")
        scores = self._index.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"chunks": self.chunks, "index": self._index}))

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        state = pickle.loads(path.read_bytes())
        obj = cls()
        obj.chunks = state["chunks"]
        obj._index = state["index"]
        return obj
