"""SEC EDGAR ingestion.

WORKING CODE: URL builders, EDGAR fair-access headers, submission-index
parsing, and a throttling decorator. These are exercised offline in tests via
fixtures; network calls are isolated in fetch_* functions marked slow.

IMPLEMENT (Week 1):
- fetch_company_filings(): page through the submissions JSON API for a CIK,
  filter by form type and date window, return accession metadata.
- fetch_accession_documents(): download the filing .htm primary document plus
  listed exhibits (8-K earnings release exhibits live here) into
  DATA_DIR/raw/{accession}/ with a manifest.json; skip if cached.
- HtmlNormalizer: htm -> plain text preserving Item/Note headings and tables
  (delegate table handling to ingestion/tables.py, week 2).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

EFTS_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q={query}&forms={forms}"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"
ARCHIVE_BASE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodash}/"
FAIR_ACCESS_UA_HELP = "https://www.sec.gov/os/accessing-edgar-data"

_RATE_LIMIT_SLEEP = 0.12  # <10 req/s, SEC published fair-access policy


@dataclass
class FilingRef:
    """Metadata for one located filing; the unit consumed by the indexer."""

    cik: str
    accession: str          # e.g. "0000320193-24-000126"
    form: str
    filing_date: str        # YYYY-MM-DD
    report_date: str = ""
    primary_doc: str = ""   # filename within the archive directory
    archive_url: str = ""

    @property
    def doc_id(self) -> str:
        return self.accession


class EdgarClient:
    """Stateless helpers + polite HTTP wrapper. Only `get_json`/`get_bytes`
    touch the network; everything else is pure and unit-testable."""

    def __init__(self, user_agent: str, cache_dir: Path | None = None) -> None:
        if not user_agent or "example.com" in user_agent:
            raise ValueError(
                "SEC_USER_AGENT must be a descriptive contact string "
                f"(see {FAIR_ACCESS_UA_HELP})"
            )
        self.user_agent = user_agent
        self.cache_dir = cache_dir
        self._last_request = 0.0

    # ---- pure builders / parsers -------------------------------------------

    @staticmethod
    def build_submissions_url(cik: str) -> str:
        return SUBMISSIONS_URL.format(cik=int(cik))

    @staticmethod
    def build_archive_url(cik: str, accession: str) -> str:
        return ARCHIVE_BASE.format(cik=int(cik), accession_nodash=accession.replace("-", ""))

    @staticmethod
    def build_fts_url(query: str, forms: str = "10-K,10-Q") -> str:
        return EFTS_SEARCH_URL.format(query=quote_plus(query), forms=quote_plus(forms))

    @staticmethod
    def parse_submissions(payload: dict[str, Any], forms: tuple[str, ...]) -> list[FilingRef]:
        """Parse the submissions JSON 'recent' block into FilingRefs.

        IMPLEMENT (Week 1): also merge historical files under 'files' when the
        requested date window predates the recent list.
        """
        recent = payload["filings"]["recent"]
        forms_set = set(forms)
        cik = str(int(payload["cik"]))
        docs = recent.get("primaryDocument", [""] * len(recent["form"]))
        out: list[FilingRef] = []
        for i, form in enumerate(recent["form"]):
            if form not in forms_set:
                continue
            accession = recent["accessionNumber"][i]
            out.append(FilingRef(
                cik=cik, accession=accession, form=form,
                filing_date=recent["filingDate"][i],
                report_date=recent.get("reportDate", [""] * len(docs))[i],
                primary_doc=docs[i],
                archive_url=EdgarClient.build_archive_url(cik, accession),
            ))
        return out

    @staticmethod
    def parse_index_json(index_text: str) -> list[dict[str, str]]:
        """Parse an EDGAR archive FilingIndex.json 'directory' entry list.
        Returns [{name, type, description}] filtered to htm/txt documents."""
        data = json.loads(index_text)
        entries = data.get("directory", {}).get("item", [])
        if isinstance(entries, dict):
            entries = [entries]
        return [
            e for e in entries
            if re.search(r"\.(htm|html|txt)$", str(e.get("name", "")), re.I)
        ]

    # ---- network (slow, marked in tests) ------------------------------------

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < _RATE_LIMIT_SLEEP:
            time.sleep(_RATE_LIMIT_SLEEP - elapsed)
        self._last_request = time.monotonic()

    def get_json(self, url: str) -> dict[str, Any]:
        """GET with fair-access headers + throttle. IMPLEMENT retries with
        tenacity (429/5xx backoff) once wired into the CLI in week 1."""
        import httpx

        self._throttle()
        resp = httpx.get(url, headers={
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
        }, timeout=30, follow_redirects=True)
        resp.raise_for_status()
        return resp.json()


@dataclass
class IngestReport:
    fetched: int = 0
    cached: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)
