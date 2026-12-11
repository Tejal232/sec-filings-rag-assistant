# Evaluation Plan

Owner: solo builder. All numbers below are **TARGETS**, never achieved results.
Measured values are written into `docs/error-analysis.md` (week 4) after runs.

## 1. Benchmark assets

| Asset | Source | Role |
|---|---|---|
| FinanceBench open sample (150 Q) | https://huggingface.co/datasets/PatronusAI/financebench (arXiv:2311.11944) | End-to-end QA accuracy; retrieval relevance via its `evidence` fields |
| Hand-labeled query set (60 Q) | Local corpus, labeled per README labeling plan | Intent-bucketed retrieval + abstention eval |
| SEC Financial Statement Data Sets (XBRL) | https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets | Numeric ground truth for answer-figure checking |
| Unanswerable probe set (10 Q) | Written by hand (questions about non-filed periods/companies) | Abstention precision |

Eval files: `data/eval/financebench.jsonl`, `data/eval/handcrafted.jsonl`.
Schema per case:

```json
{"case_id": "...", "question": "...", "intent": "numeric|definition|synthesis|comparison|unanswerable",
 "gold_doc_ids": ["..."], "gold_chunk_ids": ["..."], "gold_answer": "...",
 "answerable": true, "gold_figures": ["1,234", "12.5%"], "label_version": 1}
```

## 2. Metric definitions

Retrieval (chunk-level relevance labels):

- Recall@k (k=6,10,50): fraction of cases with >=1 gold chunk in top-k; also
  gold-chunk coverage recall@50.
- MRR@10, nDCG@10 over graded labels (gold=2, same-doc-same-section=1).

End-to-end:

- Answer accuracy: exact-figure match against `gold_figures` + LLM judge on
  150 FinanceBench answers, calibrated on a 30-question hand-check. Report
  judge-human agreement as a validity gate (TARGET >= 90% agreement).
- Citation precision: markers resolving to chunks that contain the supported
  claim (TARGET >= 95%).
- Faithfulness rate: fraction of answerable-case answers passing the
  deterministic numeric gate + hand audit (TARGET >= 90%).
- Abstention: precision/recall on the unanswerable probe set
  (TARGET precision >= 95%, recall >= 80%). Wrong-abstention on answerable
  cases tracked separately.
- Latency: p50/p95 of retrieval-only and full ask, on CPU laptop hardware.

## 3. Ablation matrix (week 3, retrieval table in README)

| System | Recall@10 | MRR@10 | nDCG@10 | p50 retrieval |
|---|---|---|---|---|
| BM25 only | baseline | | | |
| Dense (bge-m3) only | | | | |
| Hybrid RRF | | | | |
| Hybrid + rerank | TARGET best | | | |
| Hybrid + rerank + fine-tuned dense (if week-3 LoRA lands) | | | |

Generation ablation: closed-book LLM (no RAG) vs full pipeline vs pipeline
without numeric gate — the middle-vs-first delta is the project's headline
claim; the last column isolates what the deterministic gate alone catches.

## 4. Error taxonomy (week 4)

Every failed case gets exactly one primary bucket:

1. `chunk_boundary` — evidence split across chunks; fix: overlap/merge policy.
2. `retrieval_miss` — gold chunk not in top-100; fix: query expansion, fine-tune.
3. `rerank_inversion` — gold in fused list but not top-6; fix: N, prompt.
4. `generator_ignored_context` — wrong answer despite gold in context; fix: prompt/quant.
5. `gate_false_positive` — numeric gate flagged a correct answer; fix: normalization.
6. `judge_error` — human labels contradict judge; fix: judge model/prompt.

Deliverable: table of bucket -> count -> top fix -> regression status.

## 5. CI integration

- `pytest` on every push (unit: fusion, metrics, chunker, citation gate, config, API).
- `make eval-retrieval` runs the no-weights retrieval-only harness against a
  committed mini-corpus fixture; fails on >2-point regression vs last main
  baseline stored in `data/eval/baseline.json`.
- Full eval (with models) is `make eval-full`, run manually per milestone and
  recorded with the git SHA in the report.

## 6. Success criteria for "done" (TARGETs)

- Hybrid+rerank Recall@10 >= 80% and >= 10 points over BM25-only.
- Faithfulness >= 90% with abstention precision >= 95%.
- End-to-end p50 <= 10 s on laptop CPU (1-2 GPU-class not required).
- Error-analysis doc with >= 40 bucketed failures.
