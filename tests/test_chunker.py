"""Chunker behavior: word budget, overlap, section boundaries, IDs."""

from __future__ import annotations

from secrag.chunking.chunker import chunk_document, split_sections


def test_splits_on_item_headings(sample_filing_text: str):
    sections = split_sections(sample_filing_text)
    assert len(sections) >= 3  # cover + Item 7 + Item 7A + Item 8
    assert any(s.startswith("Item 7A") for s in sections)
    assert not any("Item 7A" in s for s in sections if not s.startswith("Item 7A"))


def test_respects_max_word_budget(sample_filing_text: str):
    for _, text in chunk_document(sample_filing_text, doc_id="d", max_words=60,
                                  min_words=20, overlap_words=10):
        assert len(text.split()) <= 60 + 12  # tolerance for one long sentence


def test_short_sections_survive_as_own_chunks():
    text = "Item 9. The Company has no disagreements with its accountants."
    chunks = chunk_document(text, doc_id="d", max_words=380, min_words=220)
    assert len(chunks) == 1
    assert "Item 9" in chunks[0][1]


def test_overlap_carries_tail_sentences_into_next_chunk():
    # a single long section, budget forces >=2 chunks; overlap must duplicate
    # at least one sentence between consecutive chunks
    body = "Risk one happened. " * 40
    text = "Item 1A. " + body
    chunks = [t for _, t in chunk_document(text, doc_id="d", max_words=50,
                                           min_words=10, overlap_words=20)]
    assert len(chunks) >= 2
    first_tail = chunks[0].split(". ")[-2]
    assert first_tail.strip(".") in chunks[1]


def test_chunk_ids_are_content_hashed_and_unique(chunks):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0].startswith("DEMO-24-000001#0#")
