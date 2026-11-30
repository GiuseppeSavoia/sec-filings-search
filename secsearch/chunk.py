"""Split parsed sections into passages of about 200-400 words, with the metadata search results need.

Rules:
- a chunk never crosses a section boundary; pointer-only sections (`by_reference`) are skipped;
- paragraphs are packed greedily up to MAX_WORDS. A paragraph longer than that is split into sentences, and a
  sentence longer than that into word windows. A chunk still under MIN_WORDS may grow to HARD_MAX_WORDS
  rather than being cut short;
- a short heading line is never left at the end of a chunk: it moves to the next one, with its text;
- a final chunk under MIN_WORDS is merged into the previous one if the result stays within HARD_MAX_WORDS;
  a section shorter than MIN_WORDS is one short chunk;
- every chunk is an exact slice of the section text: `section_text[char_start:char_end] == chunk text`. Hand
  labels for the evaluation can therefore point at (accession, item, quoted text) and survive re-chunking;
- `text_hash` is a hash of the normalized text: Risk Factors repeat almost verbatim across years, and the
  search can group identical passages with it.

Output: data/chunks.jsonl (one chunk per line, in a stable order: ticker, fiscal year, accession, item,
position) and data/chunks.meta.json (versions and counts).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from secsearch.http import write_atomic
from secsearch.parse import ITEM_TITLES, PARSER_VERSION, TARGET_ITEMS

CHUNKER_VERSION = 1
MIN_WORDS = 200
MAX_WORDS = 400
HARD_MAX_WORDS = 500
HEADING_MAX_WORDS = 12

_PARA_SEP = re.compile(r"\n\n")
# candidate sentence ends: punctuation, space, then a capital letter, digit, quote or parenthesis
_SENTENCE_END = re.compile(r"[.!?][\"”’)]?\s+(?=[A-Z0-9\"“‘(])")
_ABBREVIATION = re.compile(r"(?:\b(?:[A-Z]\.){1,3}|\b(?:Inc|Co|Corp|Ltd|No|Nos|Mr|Ms|Mrs|Dr|vs|etc|Jr|Sr|St|"
                           r"approx|Fig|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.)$")
_WORD = re.compile(r"\S+")


def _words(text: str) -> int:
    return len(text.split())


def _paragraphs(text: str) -> list[tuple[int, int]]:
    """Character spans of the paragraphs (separated by blank lines)."""
    spans, start = [], 0
    for m in _PARA_SEP.finditer(text):
        if m.start() > start:
            spans.append((start, m.start()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Sentence spans inside text[start:end], not splitting after abbreviations such as "U.S." or "Inc."."""
    spans, s = [], start
    for m in _SENTENCE_END.finditer(text, start, end):
        cut = m.start() + len(m.group(0).rstrip())
        if _ABBREVIATION.search(text, s, cut):
            continue
        spans.append((s, cut))
        s = m.end()
    if s < end:
        spans.append((s, end))
    return spans


def _word_windows(text: str, start: int, end: int, size: int) -> list[tuple[int, int]]:
    """Spans of at most `size` words each, for a run-on sentence longer than a chunk."""
    words = list(_WORD.finditer(text, start, end))
    return [(words[i].start(), words[min(i + size, len(words)) - 1].end()) for i in range(0, len(words), size)]


def _units(text: str, max_words: int) -> list[tuple[int, int, int]]:
    """(start, end, words) units no longer than max_words: paragraphs, else sentences, else word windows."""
    units = []
    for p_start, p_end in _paragraphs(text):
        if _words(text[p_start:p_end]) <= max_words:
            units.append((p_start, p_end))
            continue
        for s_start, s_end in _sentences(text, p_start, p_end):
            if _words(text[s_start:s_end]) <= max_words:
                units.append((s_start, s_end))
            else:
                units.extend(_word_windows(text, s_start, s_end, max_words))
    return [(s, e, _words(text[s:e])) for s, e in units]


def _is_heading(text: str) -> bool:
    return _words(text) <= HEADING_MAX_WORDS and not text.rstrip().endswith((".", ":", ";", "?", "!", ","))


def chunk_spans(text: str, min_words: int = MIN_WORDS, max_words: int = MAX_WORDS,
                hard_max: int = HARD_MAX_WORDS) -> list[tuple[int, int]]:
    """Character spans of the chunks of one section's text."""
    groups: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] = []
    for unit in _units(text, max_words):
        size = sum(u[2] for u in current)
        fits = size + unit[2] <= max_words or (size < min_words and size + unit[2] <= hard_max)
        if current and not fits:
            carry = []
            if len(current) > 1 and _is_heading(text[current[-1][0]:current[-1][1]]):
                carry = [current.pop()]          # keep a heading with the text it introduces
            groups.append(current)
            current = carry
        current.append(unit)
    if current:
        groups.append(current)
    if len(groups) > 1:
        tail, prev = groups[-1], groups[-2]
        if sum(u[2] for u in tail) < min_words and sum(u[2] for u in prev + tail) <= hard_max:
            groups[-2:] = [prev + tail]
    return [(g[0][0], g[-1][1]) for g in groups]


def text_hash(text: str) -> str:
    """Hash of the text with case, punctuation and spacing normalized."""
    normalized = " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())
    return hashlib.sha1(normalized.encode()).hexdigest()[:16]


def chunk_record(record: dict) -> list[dict]:
    """Chunks of one parsed filing (a data/sections/... record)."""
    meta = record["meta"]
    chunks = []
    for item in TARGET_ITEMS:
        section = record["sections"].get(item)
        if section is None or section["by_reference"]:
            continue
        text = section["text"]
        for position, (start, end) in enumerate(chunk_spans(text)):
            passage = text[start:end]
            chunks.append({
                "id": f"{meta['accession']}:{item}:{position}",
                "ticker": meta["ticker"],
                "company": meta.get("company"),
                "sector": meta.get("sector"),
                "fiscal_year": meta["fiscal_year"],
                "filing_date": meta["filing_date"],
                "period_of_report": meta.get("period_of_report"),
                "form": meta.get("form"),
                "item": item,
                "item_title": ITEM_TITLES.get(item, ""),
                "accession": meta["accession"],
                "document_url": meta["document_url"],
                "filing_index_url": meta.get("filing_index_url"),
                "position": position,
                "char_start": start,
                "char_end": end,
                "words": _words(passage),
                "text_hash": text_hash(passage),
                "text": passage,
            })
    return chunks


def _sort_key(chunk: dict) -> tuple:
    return (chunk["ticker"], chunk["fiscal_year"], chunk["accession"], TARGET_ITEMS.index(chunk["item"]),
            chunk["position"])


def build_chunks(data_dir: Path) -> dict:
    """Chunk every parsed filing into data/chunks.jsonl. Returns summary statistics."""
    chunks: list[dict] = []
    filings = 0
    for path in sorted((data_dir / "sections").glob("*/*.json")):
        record = json.loads(path.read_text())
        if record.get("parser_version") != PARSER_VERSION:
            raise ValueError(f"{path} was parsed by an older parser: run `secsearch parse` first")
        chunks += chunk_record(record)
        filings += 1
    chunks.sort(key=_sort_key)
    lines = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    write_atomic(data_dir / "chunks.jsonl", lines.encode())
    sizes = sorted(c["words"] for c in chunks)
    stats = {
        "chunker_version": CHUNKER_VERSION,
        "parser_version": PARSER_VERSION,
        "filings": filings,
        "chunks": len(chunks),
        "words_median": sizes[len(sizes) // 2] if sizes else 0,
        "words_max": sizes[-1] if sizes else 0,
        "under_min": sum(s < MIN_WORDS for s in sizes),
        "over_max": sum(s > MAX_WORDS for s in sizes),
        "distinct_texts": len({c["text_hash"] for c in chunks}),
    }
    write_atomic(data_dir / "chunks.meta.json", json.dumps(stats, indent=1).encode())
    return stats


def load_chunks(data_dir: Path) -> list[dict]:
    with open(data_dir / "chunks.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
