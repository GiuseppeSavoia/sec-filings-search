"""S&P 500 constituents: ticker, name, GICS sector and CIK.

Source: the constituents table on Wikipedia (it already carries the CIK), cross-checked with the SEC's
company_tickers.json for missing CIKs and for tickers outside the index. Tickers use the SEC style
(BRK-B, not BRK.B). The parsed table is cached in data/ so Wikipedia is read once.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

from secsearch.http import RateLimitedClient, fetch_cached, is_fresh, write_atomic

logger = logging.getLogger(__name__)

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# Starter universe: 30 large companies covering all 11 GICS sectors.
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA",          # Information Technology
    "GOOGL", "META",                 # Communication Services
    "AMZN", "HD", "MCD",             # Consumer Discretionary
    "WMT", "PG", "KO",               # Consumer Staples
    "JPM", "BAC", "GS", "V",         # Financials
    "UNH", "JNJ", "LLY", "PFE",      # Health Care
    "CAT", "BA", "GE",               # Industrials
    "XOM", "CVX", "COP",             # Energy
    "NEE", "DUK",                    # Utilities
    "AMT", "PLD",                    # Real Estate
    "LIN",                           # Materials
]


# Older filer CIKs for companies that moved to a new registrant (e.g. a holding-company reorganization):
# their earlier 10-Ks stay under the predecessor's CIK.
PREDECESSOR_CIKS: dict[str, tuple[int, ...]] = {
    "XOM": (34088,),   # Exxon Mobil Corp -> ExxonMobil Holdings Corp (2026)
}


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str | None
    sub_industry: str | None
    cik: int | None


def normalize_ticker(ticker: str) -> str:
    """SEC-style ticker: upper case, class separator '-' (BRK.B -> BRK-B)."""
    return ticker.strip().upper().replace(".", "-")


class _TableParser(HTMLParser):
    """Rows of the first <table> with the given id, as lists of cell texts (header row included)."""

    def __init__(self, table_id: str):
        super().__init__(convert_charrefs=True)
        self.table_id = table_id
        self.depth = 0            # nesting depth inside the target table (0: outside)
        self.done = False
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag == "table":
            if self.depth:
                self.depth += 1
            elif dict(attrs).get("id") == self.table_id:
                self.depth = 1
            return
        if self.depth != 1:
            return
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if self.done or not self.depth:
            return
        if tag == "table":
            self.depth -= 1
            self.done = self.depth == 0
        elif self.depth == 1 and tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif self.depth == 1 and tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self.depth == 1 and self._cell is not None:
            self._cell.append(data)


def parse_sp500_table(html: str) -> list[Company]:
    """Companies from the Wikipedia 'constituents' table (columns found by header name)."""
    parser = _TableParser("constituents")
    parser.feed(html)
    if not parser.rows:
        raise ValueError("S&P 500 constituents table not found")
    header = [h.lower() for h in parser.rows[0]]

    def col(*names: str) -> int | None:
        for i, h in enumerate(header):
            if any(n in h for n in names):
                return i
        return None

    i_sym, i_name, i_sector = col("symbol", "ticker"), col("security", "company"), col("gics sector")
    i_sub, i_cik = col("sub-industry", "sub industry"), col("cik")
    if i_sym is None or i_name is None:
        raise ValueError(f"Unexpected S&P 500 table header: {parser.rows[0]}")

    def cell(row: list[str], i: int | None) -> str | None:
        return row[i] if i is not None and i < len(row) and row[i] else None

    companies = []
    for row in parser.rows[1:]:
        sym = cell(row, i_sym)
        if not sym:
            continue
        cik = cell(row, i_cik)
        companies.append(Company(
            ticker=normalize_ticker(sym),
            name=cell(row, i_name) or sym,
            sector=cell(row, i_sector),
            sub_industry=cell(row, i_sub),
            cik=int(cik) if cik and cik.isdigit() else None,
        ))
    return companies


def parse_sec_tickers(data: dict) -> dict[str, tuple[int, str]]:
    """SEC company_tickers.json -> {ticker: (cik, title)}."""
    out: dict[str, tuple[int, str]] = {}
    for item in data.values():
        out.setdefault(normalize_ticker(item["ticker"]), (int(item["cik_str"]), item["title"]))
    return out


def fill_missing_ciks(companies: list[Company], sec_tickers: dict[str, tuple[int, str]]) -> list[Company]:
    """Take the CIK from the SEC ticker map where Wikipedia has none."""
    out = []
    for c in companies:
        if c.cik is None and c.ticker in sec_tickers:
            c = Company(c.ticker, c.name, c.sector, c.sub_industry, sec_tickers[c.ticker][0])
        out.append(c)
    return out


def dedupe_by_cik(companies: list[Company]) -> list[Company]:
    """One entry per filer (GOOGL and GOOG share a CIK): keep the first, drop companies without CIK."""
    seen: set[int] = set()
    out = []
    for c in companies:
        if c.cik is None:
            logger.warning("No CIK for %s: skipped", c.ticker)
        elif c.cik not in seen:
            seen.add(c.cik)
            out.append(c)
    return out


def load_sp500(client: RateLimitedClient, data_dir: Path, max_age_days: float = 30) -> list[Company]:
    """S&P 500 constituents, parsed from Wikipedia and cached as data/sp500.json."""
    cache = data_dir / "sp500.json"
    if is_fresh(cache, max_age_days):
        return [Company(**c) for c in json.loads(cache.read_text())]
    html = client.get(WIKI_SP500_URL).text
    companies = parse_sp500_table(html)
    write_atomic(cache, json.dumps([asdict(c) for c in companies], indent=1).encode())
    logger.info("S&P 500 list: %d companies", len(companies))
    return companies


def load_sec_tickers(client: RateLimitedClient, data_dir: Path, max_age_days: float = 7) -> dict[str, tuple[int, str]]:
    raw = fetch_cached(client, SEC_TICKERS_URL, data_dir / "raw" / "company_tickers.json", max_age_days)
    return parse_sec_tickers(json.loads(raw))


def resolve(tickers: list[str], sp500: list[Company], sec_tickers: dict[str, tuple[int, str]]) -> list[Company]:
    """Companies for the requested tickers: S&P 500 data first, SEC ticker map as fallback (no sector)."""
    by_ticker = {c.ticker: c for c in sp500}
    out = []
    for t in map(normalize_ticker, tickers):
        if t in by_ticker:
            out.append(by_ticker[t])
        elif t in sec_tickers:
            cik, title = sec_tickers[t]
            out.append(Company(t, title, None, None, cik))
        else:
            raise ValueError(f"Unknown ticker: {t}")
    return fill_missing_ciks(out, sec_tickers)
