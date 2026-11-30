"""Evaluation of the rankers on hand-labelled queries (eval/queries.json).

Metrics, computed on the ungrouped ranking (`search.rank`) with each query's filters:
- recall@10 = relevant chunks in the top 10 / min(10, number of relevant chunks). The denominator is capped at
  10 because several queries have more relevant chunks than fit in a top 10; without the cap a perfect top 10
  would score below 1.
- MRR = mean over queries of 1 / rank of the first relevant chunk (0 if none in the top 100).

Tuning k1 and b on the same 28 queries that measure the result would overstate it, so the tuned BM25 is
reported with 2-fold cross-validation: the queries are split into odd and even ids, the best (k1, b) on one half
(by recall@10, then MRR) is scored on the other half, and every query is scored exactly once. The best
setting on all queries is shown too, labelled as optimistic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from secsearch.index import B, BM25, K1, Index, TfIdf
from secsearch.search import Filters, rank

K = 10
DEPTH = 100
GRID_K1 = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)
GRID_B = (0.25, 0.5, 0.75, 0.9, 1.0)


@dataclass
class Scores:
    recall: dict[str, float]          # query id -> recall@10
    rr: dict[str, float]              # query id -> reciprocal rank

    def mean(self, ids: list[str] | None = None) -> tuple[float, float]:
        ids = list(self.recall) if ids is None else ids
        return (sum(self.recall[i] for i in ids) / len(ids), sum(self.rr[i] for i in ids) / len(ids))


def load_queries(path: Path, index: Index) -> list[dict]:
    """The queries, after checking that every labelled chunk still exists with the same text."""
    queries = json.loads(path.read_text())["queries"]
    known = {c["id"]: c["text_hash"] for c in index.chunks}
    for q in queries:
        if not q["relevant"]:
            raise ValueError(f"{q['id']} has no relevant passages")
        for label in q["relevant"]:
            if known.get(label["chunk"]) != label["text_hash"]:
                raise ValueError(f"{q['id']}: labelled chunk {label['chunk']} is missing or its text changed; "
                                 "the labels must be re-mapped to the current chunks")
    return queries


def _filters(q: dict) -> Filters:
    f = q.get("filters", {})
    return Filters(sector=f.get("sector"), years=tuple(f.get("years", ())), sections=tuple(f.get("sections", ())),
                   tickers=tuple(f.get("tickers", ())))


def evaluate(scorer, queries: list[dict]) -> Scores:
    chunks = scorer.index.chunks
    recall, rr = {}, {}
    for q in queries:
        relevant = {label["chunk"] for label in q["relevant"]}
        ranked = [chunks[r]["id"] for r, _ in rank(scorer, q["query"], _filters(q), DEPTH)]
        recall[q["id"]] = len(relevant.intersection(ranked[:K])) / min(K, len(relevant))
        first = next((n for n, cid in enumerate(ranked, 1) if cid in relevant), None)
        rr[q["id"]] = 1 / first if first else 0.0
    return Scores(recall, rr)


def grid(index: Index, queries: list[dict]) -> dict[tuple[float, float], Scores]:
    return {(k1, b): evaluate(BM25(index, k1, b), queries) for k1, b in product(GRID_K1, GRID_B)}


def _best(results: dict[tuple[float, float], Scores], ids: list[str]) -> tuple[float, float]:
    # ties go to the setting closest to the defaults, so a flat grid does not pick an arbitrary corner
    return max(results, key=lambda p: (*map(lambda v: round(v, 6), results[p].mean(ids)),
                                       -abs(p[0] - K1) - abs(p[1] - B)))


def cross_validate(results: dict[tuple[float, float], Scores], ids: list[str]) -> tuple[Scores, list]:
    """2-fold cross-validation over odd and even query positions. Returns the held-out scores and the folds."""
    folds = [ids[0::2], ids[1::2]]
    held_out = Scores({}, {})
    chosen = []
    for train, test in ((folds[0], folds[1]), (folds[1], folds[0])):
        params = _best(results, train)
        chosen.append((params, test))
        for i in test:
            held_out.recall[i] = results[params].recall[i]
            held_out.rr[i] = results[params].rr[i]
    return held_out, chosen


def _count(a: Scores, b: Scores, ids: list[str], sign: int) -> int:
    return sum((a.recall[i] > b.recall[i]) - (a.recall[i] < b.recall[i]) == sign for i in ids)


def report(index: Index, queries: list[dict]) -> str:
    """The evaluation as Markdown: summary table, tuning details and per-query scores."""
    ids = [q["id"] for q in queries]
    tfidf = evaluate(TfIdf(index), queries)
    default = evaluate(BM25(index), queries)
    results = grid(index, queries)
    cv, chosen = cross_validate(results, ids)
    best = _best(results, ids)
    n_rel = sum(len(q["relevant"]) for q in queries)

    def row(name: str, s: Scores) -> str:
        r, m = s.mean(ids)
        return f"| {name} | {r:.3f} | {m:.3f} |"

    lines = [
        f"{len(queries)} hand-labelled queries, {n_rel} relevant chunks, {index.n_docs} chunks indexed.",
        "",
        "| Ranker | Recall@10 | MRR |",
        "|---|---|---|",
        row("TF-IDF baseline (cosine, sublinear tf)", tfidf),
        row(f"BM25, defaults k1={K1}, b={B} (fixed before labelling)", default),
        row("BM25, k1 and b tuned with 2-fold cross-validation", cv),
        row(f"BM25, best on all queries k1={best[0]}, b={best[1]} (optimistic)", results[best]),
        "",
        f"Recall@10 = relevant chunks in the top 10 / min(10, relevant chunks); MRR uses the top {DEPTH}. "
        "Both are computed on the ungrouped ranking, with each query's filters.",
        "",
        f"BM25 (defaults) vs TF-IDF, recall@10 per query: better on {_count(default, tfidf, ids, 1)}, worse on "
        f"{_count(default, tfidf, ids, -1)}, equal on {_count(default, tfidf, ids, 0)}. With {len(ids)} queries, "
        "differences of a few points are within noise.",
        "",
        "Cross-validation folds: " + "; ".join(
            f"k1={p[0]}, b={p[1]} chosen on the other half, scored on {', '.join(t)}" for p, t in chosen),
        "",
        "| Query | Relevant | TF-IDF R@10 | BM25 R@10 | TF-IDF RR | BM25 RR |",
        "|---|---|---|---|---|---|",
    ]
    for q in queries:
        i = q["id"]
        lines.append(f"| {i} {q['query']} | {len(q['relevant'])} | {tfidf.recall[i]:.2f} | {default.recall[i]:.2f} "
                     f"| {tfidf.rr[i]:.2f} | {default.rr[i]:.2f} |")
    return "\n".join(lines) + "\n"


README_START = "<!-- eval:start (generated by `secsearch evaluate --readme README.md`) -->"
README_END = "<!-- eval:end -->"


def update_readme(path: Path, report_text: str) -> None:
    """Replace the block between the eval markers of a Markdown file with the report's summary (up to the
    per-query table), so the numbers in the README always come from the code."""
    summary = report_text.split("\n| Query |")[0].rstrip()
    text = path.read_text()
    start, end = text.find(README_START), text.find(README_END)
    if start < 0 or end < start:
        raise ValueError(f"{path} has no {README_START} ... {README_END} block")
    path.write_text(text[:start + len(README_START)] + "\n" + summary + "\n" + text[end:])
