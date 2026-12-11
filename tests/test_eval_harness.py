"""Harness: JSONL loading, retrieval aggregation, report shape.

Cases are generated in tmp_path so tests are hermetic; gold chunk_ids are
computed with the same Chunk.chunk_id logic the pipeline uses, proving the
id contract between labels and index entries.
"""

from __future__ import annotations

import json

from secrag.evaluation.harness import evaluate_retrieval, load_cases
from secrag.models import Chunk, EvalCase, Retrieved


def _pool(n: int = 30) -> list[Chunk]:
    return [Chunk(doc_id="d", chunk_index=i, text=f"t{i}") for i in range(n)]


class _StubRetriever:
    """Places each case's gold chunks at configured ranks in a fixed pool."""

    def __init__(self, cases: list[EvalCase], pool: list[Chunk], gold_rank: int = 0):
        self.cases = {c.question: c for c in cases}
        self.pool = pool
        self.gold_rank = gold_rank

    def retrieve(self, question, **kwargs):
        case = self.cases[question]
        gold = [p for p in self.pool if p.chunk_id in set(case.gold_chunk_ids)]
        rest = [p for p in self.pool if p.chunk_id not in set(case.gold_chunk_ids)]
        ordered = rest[: self.gold_rank] + gold + rest[self.gold_rank :]
        return [Retrieved(chunk=p, fused_score=1.0 / (i + 1)) for i, p in enumerate(ordered)]


def _write_cases(tmp_path) -> list[EvalCase]:
    pool = _pool()
    rows = [
        {
            "case_id": "num-1", "question": "What were net sales?", "intent": "numeric",
            "gold_chunk_ids": [pool[3].chunk_id], "gold_doc_ids": ["d"],
            "gold_answer": "$123,456 million", "answerable": True,
            "gold_figures": ["123456"], "label_version": 0,
        },
        {
            "case_id": "def-1", "question": "How does the company define adjusted margin?",
            "intent": "definition", "gold_chunk_ids": [pool[7].chunk_id, pool[8].chunk_id],
            "gold_doc_ids": ["d"], "gold_answer": "", "answerable": True,
            "gold_figures": [], "label_version": 0,
        },
        {
            "case_id": "unans-1", "question": "What did the company report for fiscal 1999?",
            "intent": "unanswerable", "gold_chunk_ids": [], "gold_doc_ids": [],
            "gold_answer": "", "answerable": False, "gold_figures": [], "label_version": 0,
        },
    ]
    (tmp_path / "handcrafted.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    return load_cases(tmp_path)


def test_load_cases_parses_schema(tmp_path):
    cases = _write_cases(tmp_path)
    assert len(cases) == 3
    assert cases[2].answerable is False
    assert cases[1].intent == "definition"


def test_evaluate_retrieval_scores_perfect_ranking(tmp_path):
    cases = _write_cases(tmp_path)
    pool = _pool()
    report = evaluate_retrieval(_StubRetriever(cases, pool, gold_rank=0), cases)
    assert report["n_cases"] == 2  # unanswerable excluded from retrieval metrics
    assert report["aggregate"]["recall_at_6"] == 1.0
    assert report["aggregate"]["mrr_at_10"] == 1.0
    assert report["targets"]["recall_at_10"] == 0.80  # target echo, not a result


def test_evaluate_retrieval_detects_missed_gold(tmp_path):
    cases = _write_cases(tmp_path)
    pool = _pool()
    report = evaluate_retrieval(_StubRetriever(cases, pool, gold_rank=15), cases)
    assert report["aggregate"]["recall_at_10"] == 0.0
    assert report["aggregate"]["recall_at_50"] == 1.0


def test_by_intent_breakdown_present(tmp_path):
    cases = _write_cases(tmp_path)
    report = evaluate_retrieval(_StubRetriever(cases, _pool()), cases)
    assert {"numeric", "definition"} <= set(report["by_intent"])
    assert report["per_case"]
