"""The one tokenizer used for documents, queries and highlighting.

- Lower-case; a token is a run of ASCII letters and digits. Hyphens and dots split tokens
  ("cyber-attack" -> cyber, attack; "10-K" -> 10, k). A possessive "'s" is dropped and other apostrophes
  are removed ("company's" -> company, "don't" -> dont).
- Single letters and English stopwords (a fixed list below, no domain words such as "company": BM25's IDF
  already discounts them) are dropped. Numbers are kept: years and form names are useful search terms.
- Stemming is a light plural stemmer, not Porter. It only folds plurals, so it rarely merges unrelated
  words ("operation" and "operating" stay apart):
      liabilities -> liability   losses -> loss   taxes -> tax   breaches -> breach   tariffs -> tariff
  Words ending in -ss, -us or -is (loss, status, analysis) and words of three letters or fewer are left as
  they are.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterator

TOKENIZER_VERSION = 1

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing done down during each either else ever every few for from
further had has have having he her here hers herself him himself his how however i if in into is it its
itself just may me might more most must my myself neither no nor not now of off on once only or other our
ours ourselves out over own per same shall she should so some such than that the their theirs them
themselves then there these they this those through thus to too under until up upon us very was we were
what when where whether which while who whom whose why will with within without would yet you your yours
yourself yourselves
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:['’][a-z]+)*", re.IGNORECASE | re.ASCII)


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    """Fold an English plural to its singular (see the module docstring)."""
    if len(word) <= 3 or not word.endswith("s") or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    return word[:-1]


def _term(raw: str) -> str | None:
    """The index term for one raw token match, or None if it is dropped."""
    raw = raw.lower().replace("’", "'")
    if raw.endswith("'s"):
        raw = raw[:-2]
    raw = raw.replace("'", "")
    if len(raw) < 2 and not raw.isdigit() or raw in STOPWORDS:
        return None
    return stem(raw)


def token_spans(text: str) -> Iterator[tuple[int, int, str]]:
    """(start, end, term) for every kept token of `text`, with offsets into the original text."""
    for m in _TOKEN.finditer(text):
        term = _term(m.group(0))
        if term is not None:
            yield m.start(), m.end(), term


def tokenize(text: str) -> list[str]:
    """The index terms of `text`, in order."""
    return [term for _, _, term in token_spans(text)]
