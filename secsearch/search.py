"""Search: filters, ranking, grouping of near-identical passages across years, and highlighting.

Two views of the same ranking:
- `rank()` returns every matching chunk (positive score) in order, with no grouping. The evaluation uses it.
- `search()` groups that ranking for people: Risk Factors repeat almost word for word from one year to the
  next, so a hit and its near-identical twins from other years of the same company and section (word-set
  Jaccard >= NEAR_DUPLICATE) become one result. The result shows the most recent year and lists the others.
  Grouping compares the word sets of whole chunks, so a passage whose chunk boundaries moved between years
  (text added or removed around it) can still appear twice.

Filters are applied to the score vector before the top results are taken, so a filter never returns fewer
results than there are matches. Ties are broken by chunk id, so the order is reproducible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from secsearch.companies import normalize_ticker
from secsearch.index import Index
from secsearch.parse import TARGET_ITEMS
from secsearch.terms import token_spans, tokenize

NEAR_DUPLICATE = 0.8
POOL = 500                      # chunks considered when grouping near-duplicates
_WORD = re.compile(r"\S+")

SECTION_ALIASES = {
    "1": "1", "business": "1",
    "1a": "1A", "risk": "1A", "risks": "1A", "risk-factors": "1A",
    "7": "7", "mda": "7", "md&a": "7", "mdna": "7",
    "7a": "7A", "market-risk": "7A",
}


@dataclass(frozen=True)
class Filters:
    sector: str | None = None
    years: tuple[int, ...] = ()
    sections: tuple[str, ...] = ()
    tickers: tuple[str, ...] = ()


@dataclass
class Hit:
    chunk: dict
    score: float
    duplicates: list[dict] = field(default_factory=list)   # near-identical chunks from other filings


def resolve_section(name: str) -> str:
    item = SECTION_ALIASES.get(name.strip().lower())
    if item is None:
        raise ValueError(f"unknown section {name!r}: use one of {', '.join(TARGET_ITEMS)} "
                         f"or {', '.join(k for k in SECTION_ALIASES if not k[0].isdigit())}")
    return item


def resolve_sector(name: str, index: Index) -> str:
    """The sector name in the data matching `name`: exact (any case), else a unique substring."""
    sectors = sorted({c["sector"] for c in index.chunks if c["sector"]})
    wanted = name.strip().lower()
    exact = [s for s in sectors if s.lower() == wanted]
    partial = [s for s in sectors if wanted in s.lower()]
    if exact or len(partial) == 1:
        return (exact or partial)[0]
    raise ValueError(f"unknown or ambiguous sector {name!r}: use one of {', '.join(sectors)}")


def mask(index: Index, filters: Filters) -> np.ndarray:
    """Boolean vector of the chunks that pass the filters."""
    keep = np.ones(index.n_docs, dtype=bool)
    sector = resolve_sector(filters.sector, index) if filters.sector else None
    sections = {resolve_section(s) for s in filters.sections}
    tickers = {normalize_ticker(t) for t in filters.tickers}
    years = set(filters.years)
    for i, c in enumerate(index.chunks):
        keep[i] = ((sector is None or c["sector"] == sector) and (not years or c["fiscal_year"] in years)
                   and (not sections or c["item"] in sections) and (not tickers or c["ticker"] in tickers))
    return keep


def _ordered(index: Index, scores: np.ndarray, limit: int | None) -> list[int]:
    """Rows with a positive score, best first, ties by chunk id; at most `limit` of them."""
    rows = np.flatnonzero(scores > 0)
    if limit is not None and len(rows) > limit:
        # keep everything tied with the limit-th score, so the tie-break below decides who stays
        cutoff = np.partition(scores[rows], len(rows) - limit)[len(rows) - limit]
        rows = rows[scores[rows] >= cutoff]
    order = sorted(rows.tolist(), key=lambda r: (-scores[r], index.chunks[r]["id"]))
    return order[:limit] if limit is not None else order


def rank(scorer, query: str, filters: Filters = Filters(), limit: int | None = None) -> list[tuple[int, float]]:
    """(row, score) of every matching chunk, best first, without grouping."""
    scores = scorer.scores(tokenize(query))
    if filters != Filters():
        scores = np.where(mask(scorer.index, filters), scores, 0.0)
    return [(r, float(scores[r])) for r in _ordered(scorer.index, scores, limit)]


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def collapse(index: Index, ranked: list[tuple[int, float]], k: int) -> list[Hit]:
    """Group near-identical chunks of the same company and section; return the best k groups."""
    groups: list[list[tuple[int, float]]] = []
    by_key: dict[tuple, list[tuple[frozenset, list]]] = {}
    for row, score in ranked:
        c = index.chunks[row]
        terms = index.term_set(row)
        candidates = by_key.setdefault((c["ticker"], c["item"]), [])
        for first_terms, members in candidates:
            if jaccard(terms, first_terms) >= NEAR_DUPLICATE:
                members.append((row, score))
                break
        else:
            if len(groups) < k:                 # once k groups exist, only join existing ones
                members = [(row, score)]
                groups.append(members)
                candidates.append((terms, members))
    hits = []
    for members in groups:
        shown = max(members, key=lambda m: (index.chunks[m[0]]["fiscal_year"], m[1]))
        others = sorted((m for m in members if m is not shown), key=lambda m: -index.chunks[m[0]]["fiscal_year"])
        hits.append(Hit(index.chunks[shown[0]], members[0][1], [index.chunks[r] for r, _ in others]))
    return hits


def search(scorer, query: str, filters: Filters = Filters(), k: int = 10, group: bool = True) -> list[Hit]:
    """The top k results for a query; near-identical passages from other years are grouped unless group=False."""
    if not group:
        return [Hit(scorer.index.chunks[r], s) for r, s in rank(scorer, query, filters, k)]
    return collapse(scorer.index, rank(scorer, query, filters, max(POOL, 20 * k)), k)


# --- highlighting --------------------------------------------------------------------------------------------

def highlight_spans(text: str, query: str) -> list[tuple[int, int]]:
    """Character spans of the words of `text` that match a query term (same tokenizer and stemmer)."""
    wanted = set(tokenize(query))
    return [(s, e) for s, e, term in token_spans(text) if term in wanted]


def snippet(text: str, spans: list[tuple[int, int]], words: int = 60) -> tuple[int, int]:
    """(start, end) of the `words`-word window of `text` with the most highlighted words."""
    bounds = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    if len(bounds) <= words:
        return 0, len(text)
    starts = np.array([s for s, _ in bounds])
    hits = np.zeros(len(bounds), dtype=np.int64)
    for s, _ in spans:
        hits[np.searchsorted(starts, s, side="right") - 1] += 1
    window = np.convolve(hits, np.ones(words, dtype=np.int64), mode="valid")   # hits in each window
    best = int(np.argmax(window))
    if window[best]:            # start a few words before the first match, keeping the last one in view
        inside = np.flatnonzero(hits[best:best + words]) + best
        best = max(inside[0] - words // 6, inside[-1] - words + 1)
        best = max(0, min(best, len(bounds) - words))
    return bounds[best][0], bounds[best + words - 1][1]
