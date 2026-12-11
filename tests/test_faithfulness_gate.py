"""Grounding gate behavior: invented markers, orphan numbers, coverage."""

from __future__ import annotations

from secrag.generation.generator import build_prompt
from secrag.grounding.citation import extract_numbers, parse_markers
from secrag.grounding.faithfulness import FaithfulnessGate
from secrag.models import Chunk, Retrieved


def _ev(i: int, text: str) -> Retrieved:
    r = Retrieved(chunk=Chunk(doc_id="d", chunk_index=i, text=text, form="10-K",
                              cik="320193", item="Item 7"))
    setattr(r, "_label_index", i)
    return r


def test_orphan_number_in_answer_forces_abstain():
    evidence = [_ev(1, "Net sales were $123,456 million in fiscal 2024.")]
    hallucinated = "Net sales were $999,999 million in fiscal 2024 [c1]."
    gate = FaithfulnessGate(threshold=0.6)
    result = gate.check(hallucinated, evidence)
    assert result.verdict == "abstain"
    assert any("numbers absent" in r for r in result.reasons)


def test_cited_number_passes_gate():
    evidence = [_ev(1, "Net sales were $123,456 million in fiscal 2024.")]
    grounded = "Net sales were $123,456 million [c1]."
    result = FaithfulnessGate(threshold=0.6).check(grounded, evidence)
    assert result.verdict == "pass"


def test_unresolved_marker_is_hard_failure():
    evidence = [_ev(1, "Some passage about margins.")]
    answer = "Margins improved sharply [c9]."
    result = FaithfulnessGate(threshold=0.0).check(answer, evidence)
    assert result.verdict == "abstain"
    assert "[c9]" in result.unresolved_markers


def test_uncited_answer_fails():
    evidence = [_ev(1, "Gross margin was 42.5 percent.")]
    result = FaithfulnessGate(threshold=0.0).check("Gross margin was 42.5 percent.", evidence)
    assert result.verdict == "abstain"
    assert any("no citation" in r for r in result.reasons)


def test_model_abstention_is_accepted_as_pass():
    evidence = [_ev(1, "Unrelated text.")]
    result = FaithfulnessGate().check("INSUFFICIENT_EVIDENCE", evidence)
    assert result.verdict == "pass"


def test_percent_and_comma_normalization_matches():
    assert "123,456" != "123456"  # raw strings differ...
    nums = extract_numbers("Revenue $123,456 million, up 2 percent, versus 42.5% margin")
    assert "123456" in nums
    assert "2%" in nums and "42.5%" in nums
    assert "million" not in " ".join(nums)


def test_parse_markers_deduplicates_and_builds_citations():
    evidence = [_ev(1, "Alpha text."), _ev(2, "Beta text.")]
    citations, unresolved = parse_markers("A [c1]. B [c2][c1].", evidence)
    assert unresolved == []
    assert {c.marker for c in citations} == {"[c1]", "[c2]"}


def test_build_prompt_labels_evidence_positionally():
    evidence = [_ev(1, "First passage."), _ev(2, "Second passage.")]
    system, user = build_prompt("What was net sales?", evidence)
    assert "[c1]" in user and "[c2]" in user
    assert "INSUFFICIENT_EVIDENCE" in system
    assert "Copy numbers exactly" in system
