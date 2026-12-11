"""Dense retrieval: FAISS flat inner-product index over normalized vectors.

WORKING CODE: index shape with numpy fallback so unit tests and the CI
eval-smoke run without faiss-cpu installed (brute-force matmul is fine below
~50k chunks; TARGET corpus ~120k chunks uses FAISS in the ml image).

IMPLEMENT (Week 2):
- FaissDenseIndex replacing NumpyDenseIndex when `faiss` is importable:
  IndexFlatIP + faiss.write_index/read_index persistence at
  INDEX_DIR/dense.faiss, chunk manifest kept in dense_meta.jsonl so IDs never
  drift between the vector file and text file.
- Week 4 scale check: IVF4096,PQ64 candidate if flat search p95 exceeds budget.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from ..models import Chunk


class DenseIndex(Protocol):
    def build(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def query(self, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...
    def save(self, dir: Path) -> None: ...


class NumpyDenseIndex:
    """WORKING CODE: exact cosine search via normalized dot product.
    Doubles as the reference implementation for the FAISS port (tests assert
    both return identical top-k orderings when faiss is available)."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None

    def build(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks/vectors length mismatch")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self._matrix = vectors / np.where(norms == 0, 1, norms)
        self.chunks = list(chunks)

    def query(self, vector: np.ndarray, k: int = 100) -> list[tuple[Chunk, float]]:
        if self._matrix is None:
            raise RuntimeError("index not built")
        v = vector / (np.linalg.norm(vector) or 1.0)
        sims = self._matrix @ v
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in order if sims[i] > 0]

    def save(self, dir: Path) -> None:
        """WORKING CODE: manifest + npy sidecar; FAISS port writes
        dense.faiss + the same manifest."""
        dir.mkdir(parents=True, exist_ok=True)
        assert self._matrix is not None
        np.save(dir / "dense.npy", self._matrix)
        with (dir / "dense_meta.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps({
                    "chunk_id": c.chunk_id, "doc_id": c.doc_id, "chunk_index": c.chunk_index,
                }) + "\n")

    def load(self, dir: Path, chunks: list[Chunk]) -> None:
        self._matrix = np.load(dir / "dense.npy")
        self.chunks = chunks
