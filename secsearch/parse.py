"""Turn a 10-K HTML document into clean text split into sections (Items 1, 1A, 7, 7A).

1. HTML -> lines. Block elements (p, div, li, headings...) end a line; each table row becomes one line flagged
   as a table line (bullet lists laid out as tables stay prose); hidden elements (display:none, e.g. the inline
   XBRL header), scripts and styles are dropped, and so is page furniture (page numbers, "Table of Contents",
   "PART I", running footers such as "24 2025 FORM 10-K", separator rules).
2. Item headings. A short line starting with "Item <number><letter>" in any case or spacing, with or without
   punctuation ("ITEM 1A.", "Item 1A:", "Item 1A —"). "Items 1 and 2." counts as Item 1. A line like "Item 1A
   of this report ..." is a cross reference, not a heading.
3. Sections. A heading opens a span that runs to the next heading of a different Item; repeats of the same
   Item (running page headers) continue it. Of all the spans of an Item the longest wins, which discards the
   table of contents (one-line spans) and cross references.
4. Fallback by title. Filings laid out as an annual report (GE, McDonald's, JPMorgan, Chevron, ExxonMobil) list
   the Items only in a cross-reference index and put a bare title ("Management's Discussion and Analysis",
   "RISK FACTORS.") on the section itself. When an Item is missing or only points elsewhere, the section is
   searched by title and ends at the next known title (another Item's title, the auditor's report, the
   financial statements...). Sub-headings that interrupt it are skipped when the title comes back as a running
   page header within a few lines. A title found inside another chosen section is only a sub-heading of it
   (market risk inside the MD&A): the Item's pointer is kept, so no text belongs to two sections.
5. Body text keeps the prose lines and drops table lines (financial tables), so a section is clean paragraphs
   separated by blank lines. A short section that only points elsewhere ("See Market Risk Management in the
   MD&A", "incorporated herein by reference to Exhibit 13") is kept and flagged `by_reference`.
"""
from __future__ import annotations

import html as htmllib
import json
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from secsearch.http import write_atomic

logger = logging.getLogger(__name__)

PARSER_VERSION = 2  # bump when the output changes: parsed files of an older version are rebuilt

TARGET_ITEMS = ("1", "1A", "7", "7A")
ITEM_TITLES = {"1": "Business", "1A": "Risk Factors", "7": "Management's Discussion and Analysis",
               "7A": "Quantitative and Qualitative Disclosures About Market Risk"}

_BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
          "header", "footer", "blockquote", "pre", "hr", "dt", "dd", "center", "form", "body"}
_SKIP = {"script", "style", "head", "title", "noscript", "ix:header"}
_VOID = {"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "wbr", "source"}
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)
BULLETS = {"•", "●", "◦", "▪", "■", "○", "◾", "-", "–", "—", "*", "·", "Ø", "ü", "§"}


def _is_prose(text: str) -> bool:
    """Mostly words, not figures."""
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    return len(text) >= 30 and digits <= 0.1 * (letters + digits)


@dataclass
class Line:
    text: str
    table: bool = False


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[Line] = []
        self._buf: list[str] = []
        self._stack: list[tuple[str, bool]] = []   # (tag, starts a hidden subtree)
        self._hidden = 0
        self._table_depth = 0
        self._row: list[str] | None = None

    # -- helpers -------------------------------------------------------------------------------------------
    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        self._buf = []
        if not text:
            return
        if self._row is not None:
            self._row.append(text)
        else:
            self.lines.append(Line(text))

    # -- parser callbacks ----------------------------------------------------------------------------------
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        hides = tag in _SKIP or bool(_HIDDEN.search(a.get("style") or "")) or "hidden" in a
        if tag not in _VOID:
            self._stack.append((tag, hides))
            if hides:
                self._hidden += 1
        if self._hidden:
            return
        if tag == "table":
            self._flush()
            self._table_depth += 1
        elif tag == "tr" and self._table_depth == 1:
            self._flush()
            self._row = []
        elif tag in ("td", "th") and self._table_depth == 1:
            self._flush()
        elif tag in _BLOCK:
            self._flush()

    def handle_startendtag(self, tag, attrs):
        if not self._hidden and tag in _BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in _VOID or not any(t == tag for t, _ in self._stack):
            return  # stray end tag
        while self._stack:
            t, hides = self._stack.pop()
            if hides:
                self._hidden -= 1
            elif not self._hidden:
                self._close(t)
            if t == tag:
                break

    def _close(self, tag: str) -> None:
        if tag == "table" and self._table_depth:
            self._flush()
            self._table_depth -= 1
        elif tag == "tr" and self._table_depth == 1 and self._row is not None:
            self._flush()
            row, self._row = [c for c in self._row if c != "\t"], None
            if len(row) >= 2 and row[0] in BULLETS and _is_prose(" ".join(row[1:])):
                self.lines.append(Line(" ".join(row[1:])))   # a bullet list laid out as a table
            elif row:
                self.lines.append(Line(" ".join(row), table=True))
        elif tag in ("td", "th") and self._table_depth == 1:
            self._flush()
            if self._row is not None:
                self._row.append("\t")   # cell boundary marker, removed below
        elif tag in _BLOCK:
            self._flush()

    def handle_data(self, data):
        if not self._hidden:
            self._buf.append(data)

    def close(self):
        super().close()
        self._flush()


_PAGE_NUMBER = re.compile(r"^(?:page\s+)?[-–—]?\s*(?:\d{1,3}|[ivxlc]{1,6})\s*[-–—]?$", re.I)
_TOC_LINK = re.compile(r"^(?:back to\s+)?(?:table of contents|index)$", re.I)
_PART = re.compile(r"^part\s+(?:i{1,3}|iv)\.?$", re.I)
_FOOTER_DOC = re.compile(r"form\s+10-?k|annual\s+report", re.I)
_FOOTER_PAGE = re.compile(r"^\d{1,3}\b|\b\d{1,3}$")


_RULE = re.compile(r"^[_\-–—=*.\s]+$")


def _is_furniture(text: str) -> bool:
    """Page numbers, 'Table of Contents' links, 'PART I' lines, running footers ('24 2025 FORM 10-K'),
    separator rules and bullets left on a line of their own."""
    if _PAGE_NUMBER.match(text) or _TOC_LINK.match(text) or _PART.match(text) or _RULE.match(text):
        return True
    if text in BULLETS:
        return True
    return len(text) <= 80 and bool(_FOOTER_DOC.search(text)) and bool(_FOOTER_PAGE.search(text))


def html_to_lines(document: str | bytes) -> list[Line]:
    """Visible text of an HTML document as lines (prose lines and table-row lines)."""
    if isinstance(document, bytes):
        document = document.decode("utf-8", errors="replace")
    parser = _TextExtractor()
    parser.feed(document)
    parser.close()
    out = []
    for line in parser.lines:
        text = htmllib.unescape(line.text).replace("\xa0", " ").replace("\t", " ")
        text = " ".join(text.split())
        if text and not _is_furniture(text):
            out.append(Line(text, line.table))
    return out


# --- headings ----------------------------------------------------------------------------------------------

_ITEM_HEADING = re.compile(
    r"^item[s]?\s*(?P<num>\d{1,2})\s*(?P<letter>[a-d])?\b"
    r"(?:\s*(?:,|and|&)\s*\d{1,2}\s*[a-d]?\b)*"          # "Items 1 and 2", "Items 7 and 7A"
    r"\s*(?P<rest>.*)$",
    re.I,
)
MAX_HEADING_CHARS = 200


def heading_item(text: str) -> str | None:
    """'1A' for 'ITEM 1A. RISK FACTORS', '1' for 'Items 1 and 2. Business and Properties', else None."""
    if len(text) > MAX_HEADING_CHARS:
        return None
    m = _ITEM_HEADING.match(text)
    if not m:
        return None
    rest = m.group("rest").strip()
    # a sentence that starts with "Item 7 of this report ..." is a cross reference, not a heading
    if rest[:1].islower() or re.match(r"(?:of|in|to|and|for|under|as|above|below|herein)\b", rest, re.I):
        return None
    return m.group("num").lstrip("0") + (m.group("letter") or "").upper()


def _norm(s: str) -> str:
    """Lower case, apostrophes dropped, other punctuation turned into spaces: "Management’s" -> "managements"."""
    s = re.sub(r"['’`]", "", s.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


# Titles that open a target section in filings laid out as an annual report, where the "Item" headings only
# appear in a cross-reference index. Item 1 needs an exact match ("Business" starts many unrelated lines).
SECTION_TITLES: dict[str, tuple[str, ...]] = {
    "1": ("business", "business summary", "business overview", "description of business",
          "description of the business"),
    "1A": ("risk factors",),
    "7": ("management's discussion and analysis",),
    "7A": ("quantitative and qualitative disclosures about market risk",
           "quantitative and qualitative disclosure about market risk"),
}
EXACT_TITLES = {"1"}
# Titles that close a section found by its title: the other 10-K items and the usual annual-report parts.
BOUNDARY_TITLES = (
    "unresolved staff comments", "cybersecurity", "properties", "legal proceedings", "mine safety disclosures",
    "market for registrant", "market for the registrant", "selected financial data",
    "financial statements and supplementary data", "changes in and disagreements", "controls and procedures",
    "other information", "directors executive officers and corporate governance", "executive compensation",
    "exhibits and financial statement schedules", "signatures", "information about our executive officers",
    "executive officers of the registrant", "management's report on internal control",
    "management's responsibility for", "management and auditor", "report of independent registered public",
    "consolidated financial statements", "consolidated statements of", "consolidated statement of",
    "notes to consolidated financial statements", "notes to the consolidated financial statements",
    "forward-looking statements", "cautionary statement", "glossary",
)
_TITLES = {item: tuple(map(_norm, aliases)) for item, aliases in SECTION_TITLES.items()}
_BOUNDARIES = tuple(map(_norm, BOUNDARY_TITLES))
OTHER = "other"


def _starts_with(normed: str, prefix: str) -> bool:
    return normed == prefix or normed.startswith(prefix + " ")


def title_kind(text: str) -> tuple[str, str] | None:
    """(item, run-in text) if the line opens a target section by its title, (OTHER, "") for a boundary
    title, None otherwise. A run-in heading ("RISK FACTORS. The following ...") may be a long line: its text
    after the title belongs to the section."""
    if not text[:1].isupper():
        return None
    head, rest = text, ""
    if len(text) > MAX_HEADING_CHARS:
        m = re.match(r"^([A-Z0-9][A-Z0-9 ’'&,\-]{3,120}?)[.:—–]\s+(.*)$", text)   # upper-case run-in heading
        if not m:
            return None
        head, rest = m.group(1), m.group(2).strip()
    normed = _norm(head)
    for item, aliases in _TITLES.items():
        for alias in aliases:
            if normed == alias or (item not in EXACT_TITLES and _starts_with(normed, alias)):
                return item, rest
    if not rest and any(_starts_with(normed, b) for b in _BOUNDARIES):
        return OTHER, ""
    return None


# --- sections ----------------------------------------------------------------------------------------------

_REFERENCE = re.compile(
    r"incorporated\s+(?:herein\s+)?by\s+reference|\brefer(?:ence\s+is\s+made)?\s+to\b|\bsee\b|"
    r"\b(?:is|are)\s+(?:included|contained|presented|set\s+forth|discussed|provided)\b|\bappears?\s+(?:in|on|under)\b|"
    r"can\s+be\s+found",
    re.I,
)
# a body this short has no content of its own: usually a pointer to another part of the filing or to an exhibit
MAX_REFERENCE_WORDS = 250
# a section found by title survives an interrupting heading if its running page header returns this soon
RESUME_WITHIN_LINES = 60


@dataclass
class Section:
    item: str
    title: str
    heading: str
    text: str
    words: int
    method: str = "item"             # "item": found by its Item heading; "title": by its section title
    by_reference: bool = False       # short body that points elsewhere ("incorporated herein by reference")
    start_line: int = 0              # span in the document's lines: [start_line, end_line)
    end_line: int = 0


@dataclass
class ParsedFiling:
    sections: dict[str, Section] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)


@dataclass
class _Span:
    start: int
    end: int
    words: int
    text: str


def _best_spans(lines: list[Line], kinds: dict[int, str], runin: dict[int, str],
                items: tuple[str, ...], resume_within: int = 0) -> dict[str, _Span]:
    """For each item, the longest span that opens at one of its headings and runs to the next heading of a
    different kind. Repeated headings of the same item (running page headers) continue the span. With
    `resume_within` > 0, an interruption (a sub-heading such as "Forward-Looking Statements" inside the MD&A)
    does not end the span if the item's running header comes back within that many lines."""
    marks = sorted(kinds)
    cum = [0]                                   # prose words before each line, to rank spans cheaply
    for ln in lines:
        cum.append(cum[-1] + (0 if ln.table else len(ln.text.split())))
    ranked: dict[str, tuple[int, int, int]] = {}  # item -> (approx words, start, end)
    for k, start in enumerate(marks):
        item = kinds[start]
        if item not in items or (k and kinds[marks[k - 1]] == item):   # running header: not a new start
            continue
        j = k + 1
        while j < len(marks):
            if kinds[marks[j]] == item:
                j += 1
                continue
            n = j
            while n < len(marks) and kinds[marks[n]] != item and marks[n] - marks[j] <= resume_within:
                n += 1
            # never resume from a table-of-contents row: a table line with no text of its own after it
            toc_row = lines[start].table and cum[marks[j]] == cum[start + 1]
            if (resume_within and n < len(marks) and kinds[marks[n]] == item
                    and marks[n] - marks[j] <= resume_within and not toc_row):
                j = n
                continue
            break
        end = marks[j] if j < len(marks) else len(lines)
        words = cum[end] - cum[start + 1]
        if item not in ranked or words > ranked[item][0]:
            ranked[item] = (words, start, end)
    best: dict[str, _Span] = {}
    for item, (_, start, end) in ranked.items():
        paras = [runin[i] if kinds.get(i) == item else lines[i].text
                 for i in range(start, end)
                 if not lines[i].table and (kinds.get(i) != item or runin.get(i))]
        text = "\n\n".join(_drop_title(paras, item))
        best[item] = _Span(start, end, len(text.split()), text)
    return best


def _drop_title(paras: list[str], item: str) -> list[str]:
    """Drop lines that only repeat the section title (after an "ITEM 1A." heading, or as a page header)."""
    aliases = set(_TITLES.get(item, ()))
    return [p for p in paras if _norm(p) not in aliases]


def _section(lines: list[Line], span: _Span, item: str, method: str) -> Section:
    return Section(item=item, title=ITEM_TITLES.get(item, ""), heading=lines[span.start].text, text=span.text,
                   words=span.words, method=method,
                   by_reference=span.words <= MAX_REFERENCE_WORDS and bool(_REFERENCE.search(span.text)),
                   start_line=span.start, end_line=span.end)


def split_sections(lines: list[Line], items: tuple[str, ...] = TARGET_ITEMS) -> ParsedFiling:
    """Sections for `items`: by Item heading, falling back to the section title when the Item is missing
    or only points elsewhere."""
    item_kinds = {i: item for i, ln in enumerate(lines) if (item := heading_item(ln.text))}
    by_item = _best_spans(lines, item_kinds, {}, items)

    weak = [it for it in items if it not in by_item or by_item[it].words <= MAX_REFERENCE_WORDS]
    by_title: dict[str, _Span] = {}
    if weak:
        title_kinds: dict[int, str] = {i: OTHER for i in item_kinds}
        runin: dict[int, str] = {}
        for i, ln in enumerate(lines):
            if i not in title_kinds and (found := title_kind(ln.text)):
                title_kinds[i], runin[i] = found
        by_title = _best_spans(lines, title_kinds, runin, tuple(weak), resume_within=RESUME_WITHIN_LINES)

    chosen: dict[str, tuple[_Span, str]] = {}
    for item in items:
        span_i, span_t = by_item.get(item), by_title.get(item)
        if span_t and span_t.words > MAX_REFERENCE_WORDS and (span_i is None or span_t.words > span_i.words):
            chosen[item] = (span_t, "title")
        elif span_i is not None and span_i.words > 0:
            chosen[item] = (span_i, "item")
    # A title found inside another section is one of its sub-headings (e.g. "Quantitative and Qualitative
    # Disclosures About Market Risk" inside the MD&A, where Item 7A points): keep the Item's pointer instead,
    # so no text is indexed twice under two sections.
    for item, (span, method) in list(chosen.items()):
        if method == "title" and any(o.start < span.end and span.start < o.end
                                     for other, (o, _) in chosen.items() if other != item):
            span_i = by_item.get(item)
            if span_i is not None and span_i.words > 0:
                chosen[item] = (span_i, "item")
            else:
                del chosen[item]
    parsed = ParsedFiling()
    for item in items:
        if item in chosen:
            parsed.sections[item] = _section(lines, chosen[item][0], item, chosen[item][1])
        else:
            parsed.missing.append(item)
    return parsed


def parse_filing(document: str | bytes, items: tuple[str, ...] = TARGET_ITEMS) -> ParsedFiling:
    return split_sections(html_to_lines(document), items)


# --- corpus --------------------------------------------------------------------------------------------------

def raw_sidecars(data_dir: Path) -> list[Path]:
    """Metadata sidecars of the downloaded filings (data/raw/<TICKER>/<accession>.json)."""
    return sorted(p for p in (data_dir / "raw").glob("*/*.json") if p.parent.name != "submissions")


def sections_path(data_dir: Path, meta: dict) -> Path:
    return data_dir / "sections" / meta["ticker"] / f"{meta['accession']}.json"


def parse_one(sidecar: Path, data_dir: Path, force: bool = False) -> dict:
    """Parse one downloaded filing into data/sections/<TICKER>/<accession>.json (skipped if up to date)."""
    meta = json.loads(sidecar.read_text())
    out = sections_path(data_dir, meta)
    if not force and out.exists():
        cached = json.loads(out.read_text())
        if cached.get("parser_version") == PARSER_VERSION and cached.get("meta") == meta:
            return cached
    parsed = parse_filing((sidecar.parent / meta["document_file"]).read_bytes())
    record = {
        "parser_version": PARSER_VERSION,
        "meta": meta,
        "sections": {item: asdict(s) for item, s in parsed.sections.items()},
        "missing": parsed.missing,
    }
    write_atomic(out, json.dumps(record, ensure_ascii=False, indent=1).encode())
    return record


def _parse_one_safe(args: tuple[Path, Path, bool]) -> tuple[str, dict | None, str | None]:
    sidecar, data_dir, force = args
    try:
        return str(sidecar), parse_one(sidecar, data_dir, force), None
    except Exception as exc:  # one bad document must not stop the corpus
        return str(sidecar), None, f"{type(exc).__name__}: {exc}"


def parse_corpus(data_dir: Path, workers: int | None = None, force: bool = False, progress=None) -> list[dict]:
    """Parse every downloaded filing, in parallel processes. Returns the parsed records."""
    jobs = [(p, data_dir, force) for p in raw_sidecars(data_dir)]
    workers = workers or min(8, os.cpu_count() or 1)
    records = []
    if workers == 1:
        results = map(_parse_one_safe, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(_parse_one_safe, jobs, chunksize=1)
    try:
        for i, (path, record, error) in enumerate(results, 1):
            if error:
                logger.error("%s: parsing failed: %s", path, error)
            else:
                records.append(record)
            if progress:
                progress(i, len(jobs), record, error)
    finally:
        if workers != 1:
            pool.shutdown()
    return records


def coverage(records: list[dict], items: tuple[str, ...] = TARGET_ITEMS) -> dict[str, dict[str, int]]:
    """Per item: how many filings have it by Item heading, by title, only as a pointer, or not at all."""
    out = {item: {"item": 0, "title": 0, "by_reference": 0, "missing": 0} for item in items}
    for r in records:
        for item in items:
            s = r["sections"].get(item)
            key = "missing" if s is None else "by_reference" if s["by_reference"] else s["method"]
            out[item][key] += 1
    return out
