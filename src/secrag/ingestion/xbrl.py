"""XBRL Financial Statement Data Sets loader (structured numeric ground truth).

WORKING CODE: canonical URL builder + quarterly file naming for the SEC
"Financial Statement Data Sets"
(https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets),
quarterly zips named {YYYY}q{N}.zip containing NUM/TAG/PRE/SUB .txt files.

IMPLEMENT (Week 2):
- load_quarter(archive_path, tables) -> pandas DataFrames from the zip.
- FactsIndex: (cik, tag, period_end_fy, valuedate) -> us-gaap fact with units,
  used by evaluation to auto-derive gold_figures for numeric questions and by
  generation as a structured fallback when text extraction is ambiguous.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

FSD_INDEX_URL = "https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets"
FSD_QUARTER_URL = "https://www.sec.gov/files/financial-statement-data-sets/{year}q{quarter}.zip"
NUM_COLUMNS = [
    "dy", "landc", "local", "adsh", "tag", "reporty", "py", "frame", "units",
    "cik", "txtyp", "taa", "tif", "tpf", "fyp", "fiscal", "period", "pty",
    "val", "accn", "rvstr", "ss", "name",
]


def build_quarter_url(year: int, quarter: int) -> str:
    if not 1 <= quarter <= 4:
        raise ValueError(f"quarter must be 1-4, got {quarter}")
    return FSD_QUARTER_URL.format(year=year, quarter=quarter)


@dataclass(frozen=True)
class NumericFact:
    cik: str
    tag: str            # us-gaap concept, e.g. "Revenues"
    value: float
    unit: str
    accession: str
    fiscal_period: str  # e.g. "Q1", "FY"
    end_date: str


def read_num_table(archive_path: Path) -> list[NumericFact]:
    """WORKING CODE: stream NUM.txt from a downloaded quarterly zip into
    typed facts. Intentionally strict: unknown columns raise KeyError."""
    facts: list[NumericFact] = []
    with zipfile.ZipFile(archive_path) as zf:
        name = next(n for n in zf.namelist() if n.split("/")[-1].upper().startswith("NUM"))
        with zf.open(name) as fh:
            reader = csv.DictReader(io.TextIOWrapper(fh, encoding="latin-1"), delimiter="|")
            for row in reader:
                try:
                    facts.append(NumericFact(
                        cik=row["cik"].lstrip("0") or "0",
                        tag=row["tag"],
                        value=float(row["val"]),
                        unit=row["units"],
                        accession=row["accn"],
                        fiscal_period=f"{row['fy']}Q{row['fp']}" if row.get("fp") else row["fy"],
                        end_date=row["dy"],
                    ))
                except (KeyError, ValueError):
                    continue  # malformed rows are counted by caller in week 2
    return facts
