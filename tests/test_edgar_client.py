"""EDGAR client pure logic: URL builders, fair-access validation, parsing."""

from __future__ import annotations

import json

import pytest

from secrag.ingestion.edgar import EdgarClient

SUBMISSIONS_FIXTURE = {
    "cik": "320193",
    "name": "Apple Inc.",
    "filings": {
        "recent": {
            "accessionNumber": ["0000320193-24-000126", "0000320193-24-000001"],
            "form": ["10-K", "8-K"],
            "filingDate": ["2024-11-01", "2024-08-01"],
            "reportDate": ["2024-09-28", "2024-08-01"],
            "primaryDocument": ["aapl-20240928.htm", "ex99_1.htm"],
        }
    },
}


def test_requires_descriptive_user_agent():
    with pytest.raises(ValueError):
        EdgarClient(user_agent="")
    with pytest.raises(ValueError):
        EdgarClient(user_agent="bot contact@example.com")  # placeholder rejected


def test_submissions_url_pads_cik():
    url = EdgarClient.build_submissions_url("6")
    assert url == "https://data.sec.gov/submissions/CIK0000000006.json"


def test_archive_url_strips_dashes():
    url = EdgarClient.build_archive_url("320193", "0000320193-24-000126")
    assert url == "https://www.sec.gov/Archives/edgar/data/320193/000032019324000126/"


def test_fts_url_encodes_query():
    url = EdgarClient.build_fts_url('gross margin "Item 7A"')
    assert url.startswith("https://efts.sec.gov/LATEST/search-index?q=")
    assert "%22Item+7A%22" in url or "%22Item%207A%22" in url


def test_parse_submissions_filters_forms():
    refs = EdgarClient.parse_submissions(json.loads(json.dumps(SUBMISSIONS_FIXTURE)), forms=("10-K",))
    assert len(refs) == 1
    assert refs[0].accession == "0000320193-24-000126"
    assert refs[0].primary_doc == "aapl-20240928.htm"
    assert refs[0].archive_url.endswith("000032019324000126/")


def test_parse_index_json_filters_htm_documents():
    payload = json.dumps({"directory": {"item": [
        {"name": "aapl-20240928.htm", "type": "EX-13", "description": "10-K"},
        {"name": "R1.htm", "type": "R", "description": "Financial Statements"},
        {"name": "image001.png", "type": "IMAGE", "description": "logo"},
    ]}})
    docs = EdgarClient.parse_index_json(payload)
    assert [d["name"] for d in docs] == ["aapl-20240928.htm", "R1.htm"]


@pytest.mark.slow
def test_live_submissions_fetch_smoke():
    """Live EDGAR call; run locally with a real UA (network, excluded from CI)."""
    import os

    ua = os.environ.get("SEC_USER_AGENT", "")
    if not ua or "example.com" in ua:
        pytest.skip("set SEC_USER_AGENT in .env to run the live EDGAR smoke test")
    client = EdgarClient(user_agent=ua)
    payload = client.get_json(EdgarClient.build_submissions_url("320193"))
    refs = EdgarClient.parse_submissions(payload, forms=("10-K",))
    assert refs and refs[0].form == "10-K"
