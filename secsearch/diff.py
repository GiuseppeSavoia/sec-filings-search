"""Year-over-year differences in a company's Risk Factors (or any parsed section): new, removed and changed
paragraphs, with the sentences that changed.

1. Both texts are split into paragraphs. Short heading lines are not compared; each paragraph remembers the
   heading above it, so a change can be located ("Competition in the technology sector").
2. Paragraphs with the same normalized text (case, punctuation and spacing ignored) are unchanged, wherever
   they are: risk factors are often reordered.
3. The remaining paragraphs are paired greedily by word-set Jaccard similarity (>= PAIR_THRESHOLD), most
   similar first. A pair is "changed"; an old paragraph left over is "removed", a new one is "added".
4. In a changed pair, difflib compares the sentence lists and reports the sentences removed and added; a
   sentence and its rewording (word similarity >= REWORDING) are kept as a pair, so the words that changed
   can be shown. A pair that differs only in four-digit years (the fiscal year rolled forward) is counted in
   `years_only` and not listed; any other change of a number (an amount, a percentage) is a normal change.
5. A paragraph left unpaired is often not new or gone but split, merged or moved: if most of its sentences
   appear somewhere in the other version, only the sentences that really appeared or disappeared are reported
   (as a change), and a paragraph with none is counted in `restructured`.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from secsearch.chunk import _is_heading, _sentences
from secsearch.parse import PARSER_VERSION

PAIR_THRESHOLD = 0.5


@dataclass
class Paragraph:
    text: str
    heading: str            # nearest heading above it ("" if none)


@dataclass
class Change:
    kind: str               # "added", "removed" or "changed"
    old: Paragraph | None
    new: Paragraph | None
    similarity: float = 0.0
    edits: list[tuple[str | None, str | None]] = field(default_factory=list)   # (old sentence, new sentence)

    @property
    def removed_sentences(self) -> list[str]:
        return [o for o, _ in self.edits if o is not None]

    @property
    def added_sentences(self) -> list[str]:
        return [n for _, n in self.edits if n is not None]

    @property
    def heading(self) -> str:
        return (self.new or self.old).heading


@dataclass
class SectionDiff:
    ticker: str
    item: str
    old_meta: dict
    new_meta: dict
    unchanged: int
    years_only: int
    restructured: int
    changes: list[Change]

    def of(self, kind: str) -> list[Change]:
        return [c for c in self.changes if c.kind == kind]


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _no_years(text: str) -> str:
    return re.sub(r"\b(?:19|20)\d\d\b", "#", _norm(text))


_BULLET = ("•", "◦", "▪", "-", "–", "—", "●", "○")
_SENTENCE_END = (".", ":", ";", "?", "!", '"', "”", ")")


def paragraphs(text: str) -> list[Paragraph]:
    """Prose paragraphs with their heading. A paragraph that starts in lower case after one that does not end a
    sentence is the same paragraph cut by a page break, and is joined back to it."""
    out, heading, previous_heading, last_was_heading = [], "", "", False
    for p in (p.strip() for p in text.split("\n\n")):
        if not p:
            continue
        if p[0].islower() and last_was_heading:
            # the "heading" was the start of a sentence cut by a page break
            out.append(Paragraph(heading + " " + p, previous_heading))
            heading, last_was_heading = previous_heading, False
        elif p[0].islower() and out and not out[-1].text.endswith(_SENTENCE_END):
            out[-1].text += " " + p
        elif _is_heading(p) and not p.startswith(_BULLET):
            previous_heading, heading, last_was_heading = heading, p, True
        else:
            out.append(Paragraph(p, heading))
            last_was_heading = False
    return out


def sentences(text: str) -> list[str]:
    return [" ".join(text[s:e].split()) for s, e in _sentences(text, 0, len(text))]


def _words(text: str) -> frozenset[str]:
    return frozenset(_norm(text).split())


REWORDING = 0.5


def _pair(removed: list[str], added: list[str]) -> list[tuple[str | None, str | None]]:
    """Pair removed and added sentences that are rewordings of each other (word similarity >= REWORDING)."""
    scored = sorted(((difflib.SequenceMatcher(None, x.split(), y.split(), autojunk=False).ratio(), i, j)
                     for i, x in enumerate(removed) for j, y in enumerate(added)), key=lambda t: (-t[0], t[1], t[2]))
    match: dict[int, int] = {}
    for ratio, i, j in scored:
        if ratio >= REWORDING and i not in match and j not in match.values():
            match[i] = j
    by_new = {j: i for i, j in match.items()}
    return ([(x, None) for i, x in enumerate(removed) if i not in match] +
            [(removed[by_new[j]] if j in by_new else None, y) for j, y in enumerate(added)])


def sentence_edits(old: str, new: str) -> list[tuple[str | None, str | None]]:
    """Sentences that differ, in order: (old, new) for a reworded sentence, (old, None) for a removed one and
    (None, new) for an added one."""
    a, b = sentences(old), sentences(new)
    edits: list[tuple[str | None, str | None]] = []
    matcher = difflib.SequenceMatcher(None, [_norm(s) for s in a], [_norm(s) for s in b], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "equal":
            edits += _pair(a[i1:i2], b[j1:j2])
    return edits


def word_diff(old: str, new: str) -> list[tuple[str, str]]:
    """(op, words) runs turning `old` into `new`: op is "=", "-" or "+"."""
    a, b = old.split(), new.split()
    runs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            runs.append(("=", " ".join(a[i1:i2])))
            continue
        if i2 > i1:
            runs.append(("-", " ".join(a[i1:i2])))
        if j2 > j1:
            runs.append(("+", " ".join(b[j1:j2])))
    return runs


def diff_texts(old_text: str, new_text: str) -> tuple[int, int, int, list[Change]]:
    """(unchanged, years_only, restructured, changes) between two versions of a section."""
    old, new = paragraphs(old_text), paragraphs(new_text)
    # 1. identical paragraphs (as a multiset: a paragraph repeated twice matches twice)
    pool: dict[str, list[int]] = {}
    for i, p in enumerate(old):
        pool.setdefault(_norm(p.text), []).append(i)
    old_left, new_left, unchanged = set(range(len(old))), [], 0
    for j, p in enumerate(new):
        same = pool.get(_norm(p.text))
        if same:
            old_left.discard(same.pop(0))
            unchanged += 1
        else:
            new_left.append(j)
    # 2. pair the rest by similarity, most similar first
    words_old = {i: _words(old[i].text) for i in old_left}
    words_new = {j: _words(new[j].text) for j in new_left}
    candidates = []
    for i, wi in words_old.items():
        for j, wj in words_new.items():
            sim = len(wi & wj) / len(wi | wj) if wi | wj else 1.0
            if sim >= PAIR_THRESHOLD:
                candidates.append((sim, i, j))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    # a sentence that still exists somewhere in the other version was moved, not added or removed
    in_old = {_norm(x) for x in sentences(old_text)}
    in_new = {_norm(x) for x in sentences(new_text)}
    changes, years_only, restructured, paired_new = [], 0, 0, set()
    for sim, i, j in candidates:
        if i not in old_left or j in paired_new:
            continue
        old_left.discard(i)
        paired_new.add(j)
        if _no_years(old[i].text) == _no_years(new[j].text):
            years_only += 1
            continue
        edits = [(o, n) for o, n in sentence_edits(old[i].text, new[j].text)
                 if not (n is None and _norm(o) in in_new) and not (o is None and _norm(n) in in_old)]
        if edits:
            changes.append(Change("changed", old[i], new[j], sim, edits))
        else:
            restructured += 1
    # 3. unpaired paragraphs: really new or gone, or split, merged or moved
    for kind, para, other in ([("added", new[j], in_old) for j in new_left if j not in paired_new] +
                              [("removed", old[i], in_new) for i in sorted(old_left)]):
        own = sentences(para.text)
        fresh = [x for x in own if _norm(x) not in other]
        survived = 1 - len(fresh) / len(own) if own else 0.0
        if survived < 0.5:
            changes.append(Change(kind, para if kind == "removed" else None, para if kind == "added" else None))
        elif not fresh:
            restructured += 1
        else:
            edits = [(None, x) for x in fresh] if kind == "added" else [(x, None) for x in fresh]
            changes.append(Change("changed", para if kind == "removed" else None, para if kind == "added" else None,
                                  survived, edits))
    order = {"added": 0, "removed": 1, "changed": 2}
    changes.sort(key=lambda c: (order[c.kind], c.similarity))       # least similar changes first
    return unchanged, years_only, restructured, changes


# --- filings on disk -----------------------------------------------------------------------------------------

def section_versions(data_dir: Path, ticker: str, item: str = "1A") -> dict[int, tuple[dict, str]]:
    """{fiscal year: (filing metadata, section text)} for one company, from data/sections/."""
    versions = {}
    for path in sorted((data_dir / "sections" / ticker.upper()).glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("parser_version") != PARSER_VERSION:
            raise ValueError(f"{path} was parsed by an older parser: run `secsearch parse` first")
        section = record["sections"].get(item)
        if section and not section["by_reference"]:
            versions[record["meta"]["fiscal_year"]] = (record["meta"], section["text"])
    return versions


def diff_years(data_dir: Path, ticker: str, old_year: int | None = None, new_year: int | None = None,
               item: str = "1A") -> SectionDiff:
    """Diff of one section between two fiscal years (default: the two most recent)."""
    versions = section_versions(data_dir, ticker, item)
    years = sorted(versions)
    if len(years) < 2:
        raise ValueError(f"{ticker.upper()}: need Item {item} in two filings, found it for "
                         f"{', '.join(map(str, years)) or 'none'}")
    available = f"available: {', '.join(map(str, years))}"
    new_year = new_year or years[-1]
    old_year = old_year or max((y for y in years if y < new_year), default=None)
    if old_year is None:
        raise ValueError(f"{ticker.upper()}: no fiscal year before {new_year} to compare with; {available}")
    if old_year >= new_year:
        raise ValueError(f"the older year ({old_year}) must come before the newer one ({new_year})")
    for y in (old_year, new_year):
        if y not in versions:
            raise ValueError(f"{ticker.upper()}: no Item {item} for fiscal year {y}; {available}")
    (old_meta, old_text), (new_meta, new_text) = versions[old_year], versions[new_year]
    return SectionDiff(ticker.upper(), item, old_meta, new_meta, *diff_texts(old_text, new_text))
