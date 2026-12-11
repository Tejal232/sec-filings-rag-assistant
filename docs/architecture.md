# Architecture

Companion to `README.md`. This document is the implementation contract for the
pipeline stages; module names map 1:1 to `src/secrag/*`.

## Design invariants

1. **Determinism at the boundary.** Every user-visible number must appear
   verbatim in a supplied evidence chunk. The gate is lexical/deterministic,
   never LLM-based, so it cannot be silently bypassed by a weak judge.
2. **Two-stage retrieval.** Recall stage (BM25 + dense, ~100 candidates each,
   fused with Reciprocal Rank Fusion) then precision stage (cross-encoder
   reranker, top-100 -> top-6). Never feed more than 8 chunks to the generator;
   context bloat is the main cause of citation drift in financial QA.
3. **Everything persists to disk.** FAISS index, BM25 index pickle, chunk
   manifest (JSONL) live under `INDEX_DIR`. The API process is read-only and
   cold-starts without touching the network or re-embedding.
4. **Eval is a first-class citizen.** `secrag.evaluation.harness` drives the
   same pipeline object the API uses. A change that cannot be measured does
   not merge.

## Stage contracts

### Ingestion (`secrag.ingestion`)

- `edgar.py`: EFTS full-text search client (`https://efts.sec.gov/LATEST/search-index`),
  submissions index parser (`https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany`
  and the JSON APIs documented at
  `https://www.sec.gov/search-filings/edgar-application-programming-interfaces`).
  Requires a descriptive `SEC_USER_AGENT`; throttle to <= 10 req/s; all raw
  HTML cached under `DATA_DIR/raw/{accession}/` so re-chunking never refetches.
- `xbrl.py`: Financial Statement Data Sets loader
  (`https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets`),
  quarterly zip -> NUM/SUB/TAG frames used as numeric ground truth.

### Chunking (`secrag.chunking.chunker`)

Section-aware: split filing text on Item/Note headings and heading hierarchy,
greedily pack sentences into 250-400-word chunks with 15-20% sentence overlap.
Each chunk carries metadata: `cik, form, accession, filing_date, item, page_hint,
doc_id, chunk_id`. Tables are normalized to markdown with the header row repeated
in every table chunk. Chunk IDs are content-hashed so incremental re-indexing is
idempotent.

### Embedding (`secrag.embedding.embedder`)

`DenseEmbedder` wraps `BAAI/bge-m3` via sentence-transformers (lazy import so
CPU-only CI never downloads weights). Query instruction prefix is applied on the
query side only, per the model card.

### Retrieval (`secrag.retrieval`)

- `sparse.py`: Okapi BM25 over an in-memory corpus (rank-bm25). Tokenizer:
  lowercase, split on non-alphanumeric except `%`, `$`, `.`, `-` inside numbers
  and identifiers like `Item 7A`.
- `dense.py`: FAISS `IndexFlatIP` over L2-normalized vectors (cosine via dot).
  Persisted with `faiss.write_index`.
- `hybrid.py`: `reciprocal_rank_fusion(rankings, k=60)` and `HybridRetriever`
  combining both arms; pure-Python fusion logic is unit-tested without models.

### Rerank (`secrag.rerank.reranker`)

Cross-encoder (`BAAI/bge-reranker-v2-m3`) scoring `(query, chunk)` pairs from
the fused list; keeps top-N (default 6). Truncates chunk text to the model
sequence limit, preferring the sentence containing the matched query span.

### Generation (`secrag.generation.generator`)

System prompt enforces: answer only from evidence; cite every sentence with
`[c1]`-style markers referencing the supplied chunk labels; output `INSUFFICIENT_EVIDENCE`
if the evidence cannot support an answer; numbers must be copied, never computed
unless the computation appears in evidence. `build_prompt()` is a pure function
(unit-tested). The `Generator` talks to any OpenAI-compatible endpoint
(vLLM/Ollama) via httpx; model/base URL from config.

### Grounding check (`secrag.grounding`)

- `citation.py`: parses `[cN]` markers, rejects unresolved IDs, extracts numeric
  tokens from the answer and checks each against the concatenation of cited
  chunks (normalized: thousands separators, percent signs, scale words).
- `faithfulness.py`: sentence-level claim extraction, lexical coverage check,
  optional LLM judge; `FaithfulnessGate` composes checks and returns
  `pass | needs_review | abstain` with per-check reasons.

### Evaluation (`secrag.evaluation`)

Metrics: recall@k, precision@k, MRR, nDCG@k (`metrics.py`, pure Python, tested).
Harness: JSONL eval cases -> run pipeline callable -> per-bucket breakdown by
`intent` -> JSON report with a `targets` block comparing to README targets.
Retrieval-only mode runs in CI without model weights (BM25 arm + fixtures).

### API (`secrag.api.app`)

`create_app(settings)` factory (test-friendly, dependency-injected pipeline).
`GET /health` (config summary, index state), `POST /v1/search` (retrieval
debug), `POST /v1/ask` (full pipeline; structured answer with citations and
verdict; 503 until an index exists). No auth in v0 — documented as a pre-
production gap.

## Data flow (request path)

```
POST /v1/ask {question}
  -> dense top100 + bm25 top100          (parallel, <50 ms + <10 ms)
  -> RRF fusion                           (<1 ms)
  -> rerank 100 -> 6                       (1-2 s CPU)
  -> generator with 6 labeled chunks       (dominant latency)
  -> citation validator + numeric gate
  -> {answer, citations[], verdict, trace_id}
```

## Failure and degradation

- Index missing -> API still boots; `/v1/ask` returns 503 with a machine-readable
  `index_status` telling the operator to run `secrag ingest`.
- Reranker load failure -> hybrid retrieval only, `degraded=true` in response.
- Gate fail -> abstain response that includes the top chunks so a human analyst
  can answer in one click; abstentions are logged for weekly review.
