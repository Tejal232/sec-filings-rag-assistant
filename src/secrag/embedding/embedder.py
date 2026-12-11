"""Dense embedding via BAAI/bge-m3 (sentence-transformers).

WORKING CODE: interface + lazy-import wrapper shape. The module must not fail
at import time without torch installed — CI runs without ML extras.

IMPLEMENT (Week 2):
- DenseEmbedder.__init__: SentenceTransformer(settings.dense_model,
  device="cpu" fallback), L2-normalize outputs so FAISS inner-product == cosine.
- encode_documents / encode_queries: bge-m3 takes an instruction prefix on the
  query side only ("Represent this sentence for searching relevant passages: ")
  per the model card at https://huggingface.co/BAAI/bge-m3.
- Week 3 LoRA fine-tune: expose a `train_jsonl` path and adapter dir; loaded
  adapter takes precedence over the base checkpoint.

The ABC `Embedder` exists so the reranker/eval harness can inject a hash-based
dummy embedder for model-free integration tests.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(ABC):
    dim: int

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


class BgeM3Embedder(Embedder):
    """Production embedder. Import of sentence-transformers happens in
    __init__ so `import secrag` stays dependency-light in CI."""

    dim = 1024

    def __init__(self, model_name: str = "BAAI/bge-m3", adapter_dir: str | None = None) -> None:
        raise NotImplementedError(
            "Week 2: wrap SentenceTransformer(model_name); apply adapter_dir "
            "when present; normalize vectors before returning."
        )

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class HashEmbedder(Embedder):
    """WORKING CODE: deterministic bag-of-hashed-tokens embedder used by
    retrieval tests and the CI eval-smoke without model weights. Not for
    production quality claims — clearly reported as such in eval reports."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)  # noqa: S324
            v[h % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode_documents(texts)
