"""Faithfulness checking and the abstention gate.

WORKING CODE: `FaithfulnessGate.check` composes three deterministic checks —
(1) all [cN] markers resolve, (2) every numeric token in the answer appears in
the concatenated CITED chunks (the cardinal-error guard from the README),
(3) lexical claim coverage: fraction of answer sentences sharing >=2 content
tokens with their cited chunks. Threshold from Settings.

IMPLEMENT (Week 4):
- LlmJudge: same local model, strict JSON verdict per claim
  (supported | contradicted | not_entailed), calibrated against the 100
  hand-labeled generations; judge runs only AFTER the deterministic gate,
  never as its replacement.
- Numeric equivalence beyond string match: scale-word aware comparison
  ("$5.6 million" vs "5,600,000") using ingestion/xbrl facts as tiebreaker.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import GroundingVerdict, Retrieved
from .citation import extract_numbers, parse_markers


@dataclass
class GateResult:
    verdict: GroundingVerdict
    reasons: list[str]
    coverage: float
    citation_count: int
    unresolved_markers: list[str]


class FaithfulnessGate:
    def __init__(self, threshold: float = 0.6) -> None:
        self.threshold = threshold

    def check(self, answer: str, evidence: list[Retrieved]) -> GateResult:
        reasons: list[str] = []
        if answer.strip().upper().startswith("INSUFFICIENT_EVIDENCE"):
            return GateResult("pass", ["correct abstention"], 1.0, 0, [])

        citations, unresolved = parse_markers(answer, evidence)
        if unresolved:
            reasons.append(f"unresolved citation markers: {unresolved}")
        if not citations:
            reasons.append("answer contains no citation markers")

        cited_text = " ".join(
            evidence[int(n) - 1].chunk.text
            for n in self._cited_ids(answer)
            if int(n) - 1 < len(evidence)
        )
        answer_nums = extract_numbers(answer)
        evidence_nums = extract_numbers(cited_text)
        orphan_nums = answer_nums - evidence_nums
        if orphan_nums:
            reasons.append(f"numbers absent from cited evidence: {sorted(orphan_nums)}")

        coverage = self._claim_coverage(answer, cited_text)
        if coverage < self.threshold:
            reasons.append(f"claim coverage {coverage:.2f} below threshold {self.threshold:.2f}")

        if reasons:
            # numeric or citation integrity failure -> abstain; soft coverage
            # failure alone -> needs_review (human escalation path).
            hard = any("unresolved" in r or "no citation" in r or "numbers absent" in r for r in reasons)
            verdict: GroundingVerdict = "abstain" if hard else "needs_review"
        else:
            verdict = "pass"
        return GateResult(verdict, reasons, round(coverage, 3), len(citations), unresolved)

    @staticmethod
    def _cited_ids(answer: str) -> list[str]:
        import re

        return re.findall(r"\[c(\d+)\]", answer)

    @staticmethod
    def _claim_coverage(answer: str, cited_text: str) -> float:
        """Fraction of answer sentences with >=2 shared content tokens with the
        cited corpus. Cheap proxy for 'the words came from somewhere real'."""
        from ..retrieval.sparse import tokenize

        ev_tokens = set(tokenize(cited_text))
        sentences = [s for s in answer.split(".") if s.strip()]
        if not sentences:
            return 0.0
        covered = sum(
            1
            for s in sentences
            if len(set(tokenize(s)) & ev_tokens) >= 2
        )
        return covered / len(sentences)
