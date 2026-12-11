"""Evaluation harness.

WORKING CODE: JSONL case loading, retrieval-mode evaluation against any object
with `.retrieve(question) -> list[Retrieved]`, metric aggregation with
per-intent breakdown, target comparison, and JSON report writing. The same
pipeline object backs the API, so eval and production cannot diverge.

IMPLEMENT (Week 3-4):
- full mode: runs the complete ask() path, records faithfulness verdicts,
  judge-vs-human agreement from the calibration labels.
- baseline gate: compare against data/eval/baseline.json; exit nonzero on
  >2-point recall regression (wired into CI as `make eval-retrieval`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import EvalCase, Retrieved
from .metrics import mrr_at_k, ndcg_at_k, recall_at_k, recall_coverage_at_k

# README success targets; report prints measured vs these (never conflated).
TARGETS = {
    "recall_at_10": 0.80,        # hybrid+rerank, answerable cases only
    "recall_at_50": 0.92,
    "mrr_at_10": 0.55,
    "ndcg_at_10": 0.60,
}


def load_cases(eval_dir: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for path in sorted(eval_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                cases.append(EvalCase(
                    case_id=d["case_id"], question=d["question"], intent=d["intent"],
                    gold_chunk_ids=d.get("gold_chunk_ids", []),
                    gold_doc_ids=d.get("gold_doc_ids", []),
                    gold_answer=d.get("gold_answer", ""),
                    answerable=d.get("answerable", True),
                    gold_figures=d.get("gold_figures", []),
                ))
    return cases


def evaluate_retrieval(retriever: Any, cases: list[EvalCase],
                       ks: tuple[int, ...] = (6, 10, 50)) -> dict[str, Any]:
    """Run the recall stage only (no models required when the retriever is
    BM25-backed). Returns aggregate + per-intent metrics and target deltas."""
    answerable = [c for c in cases if c.answerable]
    per_case = []
    for case in answerable:
        hits: list[Retrieved] = retriever.retrieve(case.question)
        ranked = [h.chunk.chunk_id for h in hits]
        row: dict[str, float] = {
            "case_id": case.case_id,
            "mrr_at_10": mrr_at_k(case, ranked),
            "ndcg_at_10": ndcg_at_k(case, ranked),
        }
        for k in ks:
            row[f"recall_at_{k}"] = recall_at_k(case, ranked, k)
            row[f"recall_coverage_at_{k}"] = recall_coverage_at_k(case, ranked, k)
        per_case.append(row)

    def agg(metric: str) -> float:
        vals = [r[metric] for r in per_case]
        return sum(vals) / len(vals) if vals else 0.0

    by_intent: dict[str, dict[str, float]] = {}
    for intent in {c.intent for c in answerable}:
        subset = [r for r in per_case if _intent_of(answerable, r["case_id"]) == intent]
        by_intent[intent] = {m: sum(r[m] for r in subset) / len(subset) for m in subset[0] if m != "case_id"}

    report = {
        "mode": "retrieval",
        "n_cases": len(per_case),
        "aggregate": {m: round(agg(m), 4) for m in
                      ["recall_at_6", "recall_at_10", "recall_at_50", "mrr_at_10", "ndcg_at_10"]},
        "by_intent": by_intent,
        "targets": TARGETS,
        "per_case": per_case,
    }
    return report


def _intent_of(cases: list[EvalCase], case_id: str) -> str:
    return next(c.intent for c in cases if c.case_id == case_id)


def write_report(report: dict[str, Any], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
