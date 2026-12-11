"""Section-aware chunking.

WORKING CODE: `chunk_document` splits normalized filing text on Item/Note
heading boundaries and greedily packs sentences into word-budgeted chunks with
sentence-level overlap. Pure function; tests assert budget, overlap, and that
heading boundaries are respected.

IMPLEMENT (Week 2):
- Metadata extraction: attach `item`, `form`, `page_hint` per chunk from the
  document outline built during HTML normalization.
- Table policy: markdown tables are atomic units — never split mid-row; repeat
  the header row in every table-derived chunk (architecture.md "chunk_boundary"
  error bucket is the driver).
- Ablation: expose min/max/overlap as Settings knobs and log chunk-count and
  mean-chunk-length distributions into the eval report.
"""

from __future__ import annotations

import re

# SEC headings that must start a new section: "Item 7.", "ITEM 7A.", "Note 5.",
_SECTION_RE = re.compile(r"(?m)^(?:Item|ITEM|Note|NOTE)\s+[0-9]+[A-Za-z]?[.:]?\s")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z$(\d\-])")


def split_sections(text: str) -> list[str]:
    """Split on Item/Note headings. Text before the first heading (cover page)
    becomes its own section so it is indexed for company-name queries."""
    marks = [m.start() for m in _SECTION_RE.finditer(text)]
    if not marks:
        return [text]
    bounds = [0, *marks, len(text)]
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:], strict=False) if text[a:b].strip()]


def chunk_document(
    text: str,
    *,
    doc_id: str,
    max_words: int = 380,
    min_words: int = 220,
    overlap_words: int = 60,
) -> list[tuple[int, str]]:
    """Return [(chunk_index, text)] respecting the word budget.

    Greedy packing: add sentences until max_words; when a section ends below
    min_words, keep it anyway (short sections are valid evidence); the last
    `overlap_words` worth of sentences from the previous chunk is prepended to
    the next chunk to survive boundary cuts.
    """
    chunks: list[tuple[int, str]] = []
    idx = 0
    for section in split_sections(text):
        sentences = [s for s in _SENT_RE.split(section) if s.strip()]
        current: list[str] = []
        current_words = 0
        for sentence in sentences:
            n = len(sentence.split())
            if current and current_words + n > max_words:
                chunks.append((idx, " ".join(current)))
                idx += 1
                # carry-over overlap
                carry: list[str] = []
                carry_words = 0
                for prev in reversed(current):
                    pw = len(prev.split())
                    if carry_words + pw > overlap_words:
                        break
                    carry.insert(0, prev)
                    carry_words += pw
                current = carry
                current_words = carry_words
            current.append(sentence)
            current_words += n
        if current:
            chunks.append((idx, " ".join(current)))
            idx += 1
    return chunks


def chunk_manifest(chunks: list[tuple[int, str]], doc_id: str) -> list[dict[str, object]]:
    """Serialize chunk metadata for the JSONL manifest written next to the
    indexes (word counts included; the eval report aggregates them)."""
    return [
        {"doc_id": doc_id, "chunk_index": i, "words": len(t.split())}
        for i, t in chunks
    ]
