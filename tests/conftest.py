"""Shared fixtures. All filing text and figures in this repo's tests are
SYNTHETIC (fictional "Demo Devices Inc."), never real filing data."""

from __future__ import annotations

import pytest

from secrag.chunking.chunker import chunk_document
from secrag.models import Chunk


@pytest.fixture()
def sample_filing_text() -> str:
    # SYNTHETIC fixture: company and all figures are fictional, not real data.
    # Newlines mirror post-HTML-normalization structure (headings on own lines).
    return (
        "Demo Devices Inc. Annual Report fiscal 2024. Cover page data here.\n"
        "Item 7. Management's Discussion and Analysis. Net sales were $123,456 million\n"
        "in fiscal 2024, up 2 percent. Services net sales were $45,678 million.\n"
        "Gross margin percentage was 42.5 percent. Operating expenses increased\n"
        "$6,789 million driven by research and development.\n"
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk.\n"
        "The Company is exposed to interest rate risk on debt of $3,210 million.\n"
        "Item 8. Financial Statements and Supplementary Data. Consolidated statements\n"
        "of operations follow for three fiscal years."
    )


@pytest.fixture()
def chunks(sample_filing_text: str) -> list[Chunk]:
    out: list[Chunk] = []
    for i, text in chunk_document(sample_filing_text, doc_id="DEMO-24-000001"):
        out.append(Chunk(doc_id="DEMO-24-000001", chunk_index=i, text=text,
                         form="10-K", cik="0000000001", item="Item 7"))
    return out
