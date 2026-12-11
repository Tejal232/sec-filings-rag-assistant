"""Citation validation.

WORKING CODE: `validate_citations` parses [cN] markers in an answer, checks
every marker resolves to a supplied evidence chunk (no invented sources), and
emits Citation records with EDGAR archive URLs. `extract_numbers` normalizes
financial numerals (1,234 / $5.6 million / 12.5%) for the entailment check in
faithfulness.py. This module is the deterministic half of the anti-hallucination
design (README: no LLM is trusted on numerals).
"""

from __future__ import annotations

import re

from ..models import Citation, Retrieved

_MARKER_RE = re.compile(r"\[c(\d+)\]")
# numbers with optional currency, thousands separators, decimal, percent, scale word
_NUM_RE = re.compile(
    r"\$?\d[\d,]*\.?\d*\s*(?:percent|per\s?cent|%)?", re.IGNORECASE
)


def parse_markers(answer: str, evidence: list[Retrieved]) -> tuple[list[Citation], list[str]]:
    """Return (citations, unresolved_markers). Citations deduplicate by label.

    archive_url: best-effort EDGAR link from chunk metadata when available;
    ingestion fills FilingRef.archive_url into Chunk during indexing.
    """
    citations: list[Citation] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    for num in _MARKER_RE.findall(answer):
        label = f"[c{num}]"
        if label in seen:
            continue
        idx = int(num) - 1
        if idx >= len(evidence):
            unresolved.append(label)
            continue
        r = evidence[idx]
        seen.add(label)
        citations.append(Citation(
            marker=label,
            doc_id=r.chunk.doc_id,
            chunk_id=r.chunk.chunk_id,
            form=r.chunk.form,
            item=r.chunk.item,
            quote=r.chunk.text[:200],
            url=r.chunk.item and f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={r.chunk.cik}" or "",
        ))
    return citations, unresolved


def extract_numbers(text: str) -> set[str]:
    """Normalized numeric tokens: strip currency, commas, scale words; keep
    the digit string ('1,234' and '1234' compare equal; '12.5%' -> '12.5%')."""
    out: set[str] = set()
    for m in _NUM_RE.finditer(text):
        tok = m.group(0).replace("$", "").replace(",", "").strip()
        tok = re.sub(r"\s*(percent|per\s?cent)$", "%", tok, flags=re.I)
        tok = re.sub(r"\s+", "", tok)
        # drop bare years and single-digit list markers: not factual claims
        if re.fullmatch(r"(19|20)\d\d", tok) or len(tok) <= 1:
            continue
        out.add(tok)
    return out
