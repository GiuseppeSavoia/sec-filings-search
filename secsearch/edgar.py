"""Find and download 10-K filings from SEC EDGAR.

For each company:
1. read the filing history from the submissions API (data.sec.gov/submissions/CIK##########.json).
   `filings.recent` holds only the latest ~1000 filings, so heavy filers (banks) may need the older pages
   listed in `filings.files`. Companies that moved to a new registrant are also read under their
   predecessor CIKs (companies.PREDECESSOR_CIKS);
2. keep original annual reports only: form "10-K". Amendments (10-K/A) and transition reports (10-KT) are
   excluded; if a period has more than one original 10-K, the latest filing wins;
3. download the primary HTML document of the latest N periods into data/raw/<TICKER>/<accession>.htm,
   next to a JSON sidecar with the metadata. A filing counts as cached only when both files exist.

Fiscal year: taken from the inline XBRL fact dei:DocumentFiscalYearFocus when the document has it (companies
label years differently: Walmart calls the year ending January 2025 "fiscal 2025", Home Depot calls the year
ending February 2025 "fiscal 2024"). Otherwise the year of the period end, minus one for 52/53-week years
that end in the first days of January.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from secsearch.companies import PREDECESSOR_CIKS, Company
from secsearch.http import HttpError, RateLimitedClient, fetch_cached, write_atomic

logger = logging.getLogger(__name__)

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{doc}"
INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{acc}-index.htm"
ANNUAL_FORM = "10-K"
SUBMISSIONS_MAX_AGE_DAYS = 7   # the filing history changes; filing documents never do
META_VERSION = 2               # bump when the sidecar fields change: older sidecars are rebuilt from disk
MANIFEST_DEPTH = 40            # past 10-Ks searched for the filings named in a manifest

_DEI_FY = re.compile(r"<ix:nonNumeric\b[^>]*\bname=[\"']dei:DocumentFiscalYearFocus[\"'][^>]*>(.*?)</ix:nonNumeric>",
                     re.I | re.S)
_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class Filing:
    accession: str
    form: str
    filing_date: str        # YYYY-MM-DD
    report_date: str        # period of report, YYYY-MM-DD ("" if missing)
    primary_document: str
    cik: int = 0            # filer that submitted it (a predecessor's CIK for older filings)


def filings_from_block(block: dict, cik: int = 0) -> list[Filing]:
    """Filings from a submissions block (column arrays: accessionNumber, form, filingDate, ...)."""
    n = len(block.get("accessionNumber", []))

    def column(name: str) -> list[str]:
        values = block.get(name) or []
        return [str(v or "") for v in values] + [""] * (n - len(values))

    return [Filing(*row, cik=cik) for row in zip(column("accessionNumber"), column("form"), column("filingDate"),
                                                 column("reportDate"), column("primaryDocument"))]


def select_annual_reports(filings: list[Filing], n: int) -> list[Filing]:
    """The latest `n` original 10-Ks, one per period of report, newest first."""
    by_period: dict[str, Filing] = {}
    for f in filings:
        if f.form != ANNUAL_FORM or not f.report_date or not f.primary_document:
            continue
        kept = by_period.get(f.report_date)
        if kept is None or f.filing_date > kept.filing_date:
            by_period[f.report_date] = f
    return [by_period[p] for p in sorted(by_period, reverse=True)[:n]]


def list_annual_reports(client: RateLimitedClient, cik: int, n: int, cache_dir: Path,
                        max_age_days: float | None = SUBMISSIONS_MAX_AGE_DAYS) -> list[Filing]:
    """The latest `n` 10-Ks of a filer, following the older submissions pages only when needed."""
    main = json.loads(fetch_cached(client, SUBMISSIONS_URL.format(cik=cik),
                                   cache_dir / f"CIK{cik:010d}.json", max_age_days))
    filings = filings_from_block(main.get("filings", {}).get("recent", {}), cik)
    for page in main.get("filings", {}).get("files", []):   # older pages, newest first
        if len(select_annual_reports(filings, n)) >= n:
            break
        name = page["name"]
        data = json.loads(fetch_cached(client, SUBMISSIONS_PAGE_URL.format(name=name), cache_dir / name,
                                       max_age_days))
        filings += filings_from_block(data, cik)
    return select_annual_reports(filings, n)


def list_company_reports(client: RateLimitedClient, company: Company, n: int, cache_dir: Path,
                         max_age_days: float | None = SUBMISSIONS_MAX_AGE_DAYS) -> list[Filing]:
    """The latest `n` 10-Ks of a company across its current and predecessor CIKs."""
    if company.cik is None:
        raise ValueError(f"No CIK for {company.ticker}")
    filings: list[Filing] = []
    for cik in (company.cik, *PREDECESSOR_CIKS.get(company.ticker, ())):
        filings += list_annual_reports(client, cik, n, cache_dir, max_age_days)
    return select_annual_reports(filings, n)


def document_url(cik: int, f: Filing) -> str:
    return ARCHIVE_URL.format(cik=cik, folder=f.accession.replace("-", ""), doc=f.primary_document)


def index_url(cik: int, f: Filing) -> str:
    return INDEX_URL.format(cik=cik, folder=f.accession.replace("-", ""), acc=f.accession)


def fiscal_year_from_document(html: bytes) -> int | None:
    """dei:DocumentFiscalYearFocus from an inline XBRL document, if present."""
    m = _DEI_FY.search(html.decode("utf-8", errors="ignore"))
    if not m:
        return None
    year = re.search(r"\b(19|20)\d{2}\b", _TAG.sub("", m.group(1)))
    return int(year.group(0)) if year else None


def fiscal_year_from_period(report_date: str) -> int:
    """Fallback: year of the period end; a 52/53-week year ending Jan 1-7 belongs to the previous year."""
    d = date.fromisoformat(report_date)
    return d.year - 1 if d.month == 1 and d.day <= 7 else d.year


def local_paths(raw_dir: Path, company: Company, f: Filing) -> tuple[Path, Path]:
    folder = raw_dir / company.ticker
    suffix = Path(f.primary_document).suffix.lower() or ".htm"
    return folder / f"{f.accession}{suffix}", folder / f"{f.accession}.json"


def download_filing(client: RateLimitedClient, company: Company, f: Filing, raw_dir: Path) -> dict:
    """Primary document + metadata sidecar of one filing (no network if both are already on disk)."""
    doc_path, meta_path = local_paths(raw_dir, company, f)
    if doc_path.exists() and meta_path.exists():
        cached = json.loads(meta_path.read_text())
        if cached.get("meta_version") == META_VERSION:
            return cached
    assert company.cik is not None
    filer = f.cik or company.cik
    html = fetch_cached(client, document_url(filer, f), doc_path)
    fy = fiscal_year_from_document(html)
    meta = {
        "meta_version": META_VERSION,
        "ticker": company.ticker,
        "cik": company.cik,
        "filer_cik": filer,
        "company": company.name,
        "sector": company.sector,
        "sub_industry": company.sub_industry,
        "form": f.form,
        "accession": f.accession,
        "filing_date": f.filing_date,
        "period_of_report": f.report_date,
        "fiscal_year": fy if fy is not None else fiscal_year_from_period(f.report_date),
        "fiscal_year_source": "dei" if fy is not None else "period",
        "primary_document": f.primary_document,
        "document_file": doc_path.name,
        "document_url": document_url(filer, f),
        "filing_index_url": index_url(filer, f),
    }
    write_atomic(meta_path, json.dumps(meta, indent=1).encode())   # written last: marks the filing complete
    return meta


def download_company(client: RateLimitedClient, company: Company, n: int, data_dir: Path,
                     submissions_max_age_days: float | None = SUBMISSIONS_MAX_AGE_DAYS,
                     accessions: set[str] | None = None) -> list[dict]:
    """The latest `n` 10-Ks of a company, downloaded or read from the cache. With `accessions`, exactly those
    filings instead (a pinned manifest), whatever their age."""
    depth = MANIFEST_DEPTH if accessions is not None else n
    filings = list_company_reports(client, company, depth, data_dir / "raw" / "submissions", submissions_max_age_days)
    if accessions is not None:
        filings = [f for f in filings if f.accession in accessions]
    return [download_filing(client, company, f, data_dir / "raw") for f in filings]


def write_manifest(data_dir: Path, path: Path) -> list[dict]:
    """Pin the downloaded filings (ticker, accession, fiscal year) to a JSON file, so the corpus can be rebuilt."""
    rows = []
    for sidecar in sorted((data_dir / "raw").glob("*/*.json")):
        if sidecar.parent.name == "submissions":
            continue
        meta = json.loads(sidecar.read_text())
        rows.append({"ticker": meta["ticker"], "accession": meta["accession"], "fiscal_year": meta["fiscal_year"]})
    rows.sort(key=lambda r: (r["ticker"], r["fiscal_year"], r["accession"]))
    lines = ",\n".join("  " + json.dumps(r) for r in rows)              # one filing per line: readable diffs
    path.write_text('{"filings": [\n' + lines + "\n]}\n")
    return rows


def read_manifest(path: Path) -> dict[str, set[str]]:
    """{ticker: accessions} from a manifest written by `write_manifest`."""
    out: dict[str, set[str]] = {}
    for row in json.loads(path.read_text())["filings"]:
        out.setdefault(row["ticker"], set()).add(row["accession"])
    return out


def download_all(client: RateLimitedClient, companies: list[Company], n: int, data_dir: Path,
                 submissions_max_age_days: float | None = SUBMISSIONS_MAX_AGE_DAYS,
                 progress=None, manifest: dict[str, set[str]] | None = None) -> dict[str, list[dict]]:
    """Download every company; one failing company is logged and skipped, not fatal."""
    out: dict[str, list[dict]] = {}
    for i, company in enumerate(companies, 1):
        try:
            pinned = None if manifest is None else manifest.get(company.ticker, set())
            out[company.ticker] = download_company(client, company, n, data_dir, submissions_max_age_days, pinned)
        except (HttpError, ValueError) as exc:
            logger.error("%s: download failed: %s", company.ticker, exc)
            out[company.ticker] = []
        if progress:
            progress(i, len(companies), company, out[company.ticker])
    return out
