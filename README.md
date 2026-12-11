# SEC Filings RAG Assistant

Production-grade retrieval-augmented QA over SEC filings (10-K, 10-Q, earnings-call transcripts) with hybrid retrieval, reranking, citation grounding, faithfulness gating, and an offline evaluation harness — running entirely on $0 infrastructure.

## Problem statement, target user, business impact

Junior and mid-level equity analysts spend 10-20 hours (ESTIMATED, industry-common range, not a measured result) per company per quarter digging through 80-300 page 10-Ks, 10-Qs, and call transcripts to answer narrow factual questions: "What was the FY2024 non-GAAP adjusted EBITDA margin and how did management define it?" Generic chatbots hallucinate figures and invent citations — in a financial context a compliance hazard, not a UX bug. Analysts need auditable answers: every number and claim traceable to a specific filing, page, and quoted passage.

Target user: buy-side/sell-side research analysts and financial-data contractors who cannot paste filings into consumer LLMs for confidentiality and accuracy reasons.

Business impact: reduce time-to-answer for document-grounded financial questions from hours to seconds, with an audit trail (citations + faithfulness verdict) safe enough to drop into a research note. The metric that sells this is abstention quality: the system says "insufficient evidence" instead of inventing a number.

## Why this is L4-level

- It is a full ML system, not a notebook: ingestion, chunking policy ablation, two-stage retrieval (recall-oriented then precision-oriented), generation with structured grounding, a verification layer, and an evaluation harness that gates changes in CI.
- Every design decision is falsifiable against a benchmark (FinanceBench-derived eval set), reported with error analysis.
- It handles the hard RAG failure modes practitioners hit: table-heavy filings, multi-hop numeric questions, near-duplicate risk-factor boilerplate, and confidently hallucinated figures.
- Cost engineering is in the spec: all models run locally; the cloud deployment is bounded by named free-tier ceilings with a written upgrade path.

## Datasets

Corpus (retrieval ground truth, unlabeled):

- SEC EDGAR full-text search (EFTS) API — `https://efts.sec.gov/LATEST/search-index` — programmatic discovery of filings; UI at `https://www.sec.gov/edgar/search/`. Used to locate 10-K/10-Q accession archives; documents fetched from `https://www.sec.gov/Archives/edgar/data/...`. SEC fair-access rules apply: declare a descriptive User-Agent, keep <= 10 requests/sec (SEC published policy), cache aggressively.
- SEC Financial Statement Data Sets (XBRL) — `https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets` — quarterly zips (NUM, SUB, TAG tables). Used as structured ground truth for numeric QA and as a cross-check that extracted figures match tagged facts.
- A curated local corpus of ~300-500 documents (TARGET) across ~20 large-cap filers, 4-6 quarters, forms 10-K/10-Q/8-K earnings exhibits; a handful of earnings-call transcripts collected manually from company IR pages (week 2).

Evaluation set:

- FinanceBench — `https://huggingface.co/datasets/PatronusAI/financebench` (paper: arXiv:2311.11944). The open 150-question sample is used for retrieval and answerability eval; license is noncommercial, fine for a portfolio project.
- nuXtract (Lewis et al., labeled SEC-document extraction corpus): referenced for label-schema inspiration only; I could not verify a public access URL at writing time, so it is NOT in the critical path (access is request-gated; treat as optional).

## Labeling plan

Gold data is small and human-made; quality over quantity.

1. Week 1: convert FinanceBench's 150 open questions into the eval schema (`question, evidence docs, gold answer, answerable`). For ~40 of them, the dataset's own `evidence` file/page fields supply retrieval labels directly.
2. Week 2: hand-write 60 additional queries over the local corpus spanning 6 intent classes (single-fact lookup, numeric computation, definition/disclosure search, multi-section synthesis, cross-year comparison, unanswerable). For each, mark 1-5 gold evidence chunks by reading chunk lists — ~3-5 min/query, ~4 hours total, realistic for a solo builder.
3. Week 3: label 100 model-generated answers as grounded / partially grounded / hallucinated / correct-abstention / wrong-abstention for the faithfulness-calibration study. Sole labeler; 20 labels re-done after one week as a self-consistency check (report agreement rate as TARGET >= 90%).

Labels live in `data/eval/*.jsonl`, versioned in git with a `label_version` field.

## System architecture

```mermaid
flowchart TD
    A[EDGAR EFTS / XBRL] --> B[Ingestion: fetch, parse HTML/htm, normalize]
    B --> C[Section-aware chunker: 250-400 words, metadata: form, cik, accession, item/page]
    C --> D1[Dense index: BGE-M3 embeddings, FAISS flat-IP on disk]
    C --> D2[Sparse index: BM25 over tokenized chunks]
    Q[User query] --> R1[Dense top-100]
    Q --> R2[BM25 top-100]
    D1 --> R1
    D2 --> R2
    R1 --> H[Reciprocal Rank Fusion]
    R2 --> H
    H --> RR[Reranker: bge-reranker-v2-m3, top-100 -> top-6]
    RR --> G[Generator: local instruct LLM, cite-as-[cN] prompt]
    G --> GC[Citation validator: markers resolve to supplied chunks]
    GC --> FC[Faithfulness checker: claim coverage + numeric entailment gate]
    FC -->|pass| AN[Answer + citations + verdict]
    FC -->|fail| AB[Abstain with retrieval trace]
    AN --> E[Evaluation harness: recall@k, MRR, nDCG, groundedness, abstention F1]
    AB --> E
```

The pipeline is one process, two modes: `indexer` (batch, diagram left) and `api` (online, right). Everything persists to local volumes so the API cold-starts without re-embedding.

## Tech stack

Python 3.11, PyTorch, FastAPI, Uvicorn, httpx, dataclass config, FAISS (faiss-cpu), rank-bm25, sentence-transformers/transformers, pytest, ruff, mypy, Docker + docker-compose, GitHub Actions (CI). AWS is a deployment target only: EC2, S3, CloudWatch, Lambda, API Gateway, DynamoDB (ceilings in Deployment design).

## Models, baselines, and rationale for each

- Dense retriever: `BAAI/bge-m3` (fine-tuned on a financial corpus, LoRA, week 3). Rationale: 1024-dim, multilingual, handles long financial prose, CPU-viable; also emits learned sparse weights (backup for the sparse arm). Baseline to beat: untuned bge-m3.
- Sparse retriever: Okapi BM25 (rank-bm25, k1=1.2, b=0.75 defaults, tuned week 3). Rationale: exact identifiers ("Item 7A", "ASC 606", ticker strings) are where dense models blur; zero training cost.
- Reranker: `BAAI/bge-reranker-v2-m3` cross-encoder over fused top-100. Rationale: same tokenizer family as bge-m3, strong on retrieval benchmarks, ~150 ms for 100 pairs on a laptop GPU / ~1-2 s CPU (TARGET).
- Generator: 7-8B instruct model served locally (e.g., Qwen2.5-7B-Instruct via Ollama or vLLM; int4 quantization acceptable). Rationale: the $0 constraint rules out paid APIs for the primary path; 7B class suffices for extractive-with-citation when top-6 context is tight.
- Faithfulness: first a deterministic lexical/numeric entailment gate (free, always-on), then an LLM-as-judge pass (same local model, structured verdict) calibrated against the 100 hand-labeled answers.
- Baselines (all reported in the eval harness, week 3): BM25-only, dense-only, hybrid-no-rerank, and closed-book LLM (no retrieval) to quantify the hallucination rate retrieval+grounding removes.

## Evaluation metrics, error analysis, success targets

Retrieval (against gold chunks): Recall@10, Recall@50, MRR@10, nDCG@10. End-to-end: answer accuracy on FinanceBench subset vs its `correct_answer` (LLM judge + 30-question hand check), citation precision (all markers resolve), faithfulness rate on hand-labeled generation set, abstention precision/recall on the 10 injected unanswerable questions. Latency p50/p95 for the retrieval stage on CPU.

Targets (TARGETs, not results): hybrid+rerank Recall@10 >= 80% vs BM25-only baseline; faithfulness >= 90% on answerable questions; abstention precision >= 95% on unanswerable (answering an unanswerable question with a fabricated number is the cardinal error); closed-book hallucination rate documented as the motivating delta.

Error analysis is a deliverable: week 4 writes `docs/error-analysis.md` bucketing every failed case into {chunking boundary cut evidence, retrieval miss, rerank inversion, generator ignored context, judge error} with per-bucket fixes. CI runs retrieval eval on every push; a metric regression beyond 2 points fails the build.

## Deployment design (latency, cost, scaling, monitoring)

Primary deployment: local Docker Compose (api + indexer services, volume-mounted indexes) — $0 forever. Model weights cached in `~/.cache/huggingface` via a compose volume.

Cloud demo bound (optional, week 5), AWS free-tier ceilings named explicitly:

- EC2: 750 hr/month t2.micro/t3.micro (legacy 12-month tier). 2 GB RAM cannot hold a 7B model — EC2 hosts only the FastAPI layer, calling a HF-hosted inference endpoint (free tier) for generation: an architecture demo, not the real system.
- Lambda: 1M requests + 400K GB-s/month (no-cost tier): viable for a retrieval-only endpoint (precomputed FAISS index from S3 into /tmp, 512 MB limit) — a documented degraded mode.
- API Gateway: 1M calls/month (no-cost tier) in front of Lambda.
- S3: 5 GB storage standard tier — the index snapshot (TARGET <= 1 GB for 500 docs at int8) fits.
- DynamoDB: 25 GB storage — query logs and eval telemetry.
- CloudWatch: basic metrics free; custom metric budget is small (<= 10, TARGET).
- Caveat: accounts created after July 15, 2025 get the credits-based Free Plan (up to $200 credits, 6 months) instead of the legacy 12-month tiers; the plan fits inside those credits. Nothing always-on accrues: the EC2 instance is stopped by script outside demo windows.
- Local Docker substitutes and upgrade paths: pgvector/Qdrant container -> Amazon OpenSearch (when corpus > single-node memory); in-process BM25 -> OpenSearch hybrid queries; local vLLM -> SageMaker endpoint or Bedrock (when p95 > 5 s must be fixed by hardware); cron-indexer -> EventBridge + Lambda step functions.

Latency budgets (TARGET, laptop-class hardware): ingestion/refresh runs out of band; retrieval (dense+BM25+RRF+rerank) p50 <= 1.5 s CPU / 300 ms GPU; generation dominates at p50 3-8 s local. Scaling: stateless API behind an ALB, index sharded by CIK, and query->answer caching (analyst queries cluster hard). Monitoring: structured JSON logs, request trace IDs, a daily eval-snapshot job on a labeled sample, a retrieval-latency histogram, and an abstention-rate alert (a spike means the index drifted or broke).

## Risks, failure modes, mitigations

- Tables and multi-column financials break naive chunkers -> section-aware chunking with table-to-markdown normalization, XBRL numbers as a structured fallback, flagged in the error taxonomy.
- Hallucinated figures in a regulated domain -> hard gate: no numeric token in the answer may be absent from cited chunks (deterministic check); a violation forces abstention. The judge never silently replaces this gate.
- SEC rate limiting / fair-access policy -> descriptive UA, <= 10 req/s, local archive cache, incremental indexing by accession number.
- 7B generator underperforms on multi-hop synthesis -> scope demo questions to extractive + single-compute; stretch: larger model via free HF inference.
- LLM-judge miscalibration -> calibrate the judge against 100 hand labels before trusting any judge-reported number; report judge-vs-human agreement.
- Scope creep in 5 weeks -> the eval harness exists by week 2 and gates all later feature work; reranker and fine-tune are the designated cut lines.

## Week-by-week plan

- Week 1: EDGAR ingestion (EFTS search, accession fetch, HTML-to-text), section-aware chunker, BM25-only retrieval, config/CLI/API skeleton, Dockerized, CI green. Deliverable: `/search` endpoint with BM25 + metadata.
- Week 2: dense arm (bge-m3 + FAISS), RRF fusion, FinanceBench eval set converted to `data/eval/financebench.jsonl`, retrieval harness in CI (recall/MRR/nDCG), 60 self-labeled queries. Deliverable: first ablation table (BM25 vs dense vs hybrid).
- Week 3: bge-reranker-v2-m3 stage; generator with cite-as-[cN] prompting; citation validator + numeric-entailment gate; baseline matrix incl. closed-book; LoRA fine-tune of bge-m3 if time-boxed 2 days allows, else skip (pre-declared cut).
- Week 4: faithfulness judge + 100-label calibration study; abstention UX; end-to-end eval on FinanceBench subset; error-analysis doc with buckets and fixes; two highest-value fixes landed and re-eval'd.
- Week 5: ops polish — structured logging, latency histograms, index refresh job, README screenshots/GIF, deploy demo box (stopped after demo), write-up of targets-vs-measured table, archive clean repo state.

## Repository layout

```
sec-filings-rag-assistant/
  README.md
  LICENSE  pyproject.toml  requirements.txt  Makefile  Dockerfile
  docker-compose.yml  .env.example  .gitignore
  .github/workflows/ci.yml
  docs/
    architecture.md  evaluation-plan.md
  data/eval/           # FinanceBench-converted + hand-labeled JSONL
  src/secrag/
    config.py models.py cli.py
    ingestion/  chunking/  embedding/  retrieval/  rerank/
    generation/  grounding/  evaluation/  api/
  tests/               # behavior-named pytest suites
```

## Resume bullets

All figures below are plan targets, not achieved results.

- Engineered a hybrid RAG assistant over 500+ SEC filings (BM25 + fine-tuned BGE-M3 + cross-encoder rerank) with citation grounding and a deterministic numeric-entailment gate, targeting 80%+ Recall@10 on FinanceBench-derived evals and 95%+ abstention precision on unanswerable questions, in a $0-infra FastAPI/Docker service with CI-gated evaluation.
- Built an offline faithfulness evaluation harness (recall/MRR/nDCG + groundedness + judge-vs-human calibration) that caught retrieval and grounding regressions in GitHub Actions, reducing fabricated-figure leakage to a hard-gated zero by design and cutting analyst time-to-evidence from hours to a target <10 s p50.

## Stretch goals

- BGE-M3 learned-sparse arm replacing BM25 (single model, both retrieval modes).
- Multi-hop decomposition (query planner issuing sub-queries per fiscal year) with the same harness proving the delta.
- Streaming answers with progressive citation validation.
- Cross-filing temporal queries (same metric across 8 quarters) joining XBRL facts with filing text.
- Public demo dataset snapshot plus a one-page report if the eval numbers justify it.
