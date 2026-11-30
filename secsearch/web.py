"""Minimal web page (FastAPI): search with filters and highlighted passages, and year-over-year Risk Factors diffs.

Run it with `secsearch serve` (needs the [web] extra). Pages are plain server-rendered HTML with no JavaScript;
every piece of filing text is HTML-escaped. The same data is available as JSON under /api/search and /api/diff.
"""
from __future__ import annotations

from html import escape
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from secsearch import diff as yoy
from secsearch import search as srch
from secsearch.index import BM25, Index
from secsearch.parse import ITEM_TITLES, TARGET_ITEMS

EXAMPLES = ["tariffs on imports from China", "debt covenant", "export restrictions on advanced chips",
            "Medicare drug price negotiation", "data center electricity demand"]

CSS = """
:root { --fg:#1b1f24; --muted:#59636e; --line:#d8dee4; --bg:#fff; --card:#f6f8fa; --accent:#0b5cad;
        --mark:#fff2a8; --add:#dafbe1; --add-fg:#116329; --del:#ffebe9; --del-fg:#a40e26; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e6edf3; --muted:#9198a1; --line:#3d444d; --bg:#0d1117; --card:#151b23; --accent:#4493f8;
          --mark:#5c4b00; --add:#12361f; --add-fg:#7ee2a0; --del:#3c1618; --del-fg:#ffa198; } }
* { box-sizing: border-box; }
body { margin:0; font:15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       color:var(--fg); background:var(--bg); }
header { border-bottom:1px solid var(--line); padding:14px 16px; display:flex; gap:20px; align-items:baseline;
         flex-wrap:wrap; }
header b { font-size:17px; } header a { color:var(--muted); text-decoration:none; }
header a.on { color:var(--fg); font-weight:600; }
main { max-width:980px; margin:0 auto; padding:16px; }
form { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
input, select, button { font:inherit; padding:7px 9px; border:1px solid var(--line); border-radius:6px;
                        background:var(--bg); color:var(--fg); }
input[name=q] { flex:1 1 320px; } button { background:var(--accent); color:#fff; border:0; cursor:pointer; }
.muted { color:var(--muted); font-size:13px; } .examples a { margin-right:12px; }
a { color:var(--accent); }
.hit, .change { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px;
                margin:10px 0; }
.meta { font-size:13px; color:var(--muted); margin-bottom:6px; } .meta b { color:var(--fg); }
mark { background:var(--mark); color:inherit; padding:0 1px; }
h2 { font-size:16px; margin:24px 0 4px; } h3 { font-size:13px; color:var(--muted); margin:14px 0 0;
                                              text-transform:uppercase; letter-spacing:.03em; }
.add { background:var(--add); color:var(--add-fg); } .del { background:var(--del); color:var(--del-fg); }
ins { background:var(--add); color:var(--add-fg); text-decoration:none; }
del { background:var(--del); color:var(--del-fg); }
.line { padding:3px 6px; border-radius:4px; margin:3px 0; }
.summary { display:flex; gap:16px; flex-wrap:wrap; margin:8px 0; }
.summary span { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:4px 10px; }
"""


def _page(title: str, active: str, body: str) -> HTMLResponse:
    nav = "".join(f'<a href="{href}" class="{"on" if name == active else ""}">{label}</a>'
                  for name, href, label in (("search", "/", "Search"), ("diff", "/diff", "Risk Factors diff")))
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title>
<link rel="icon" href="data:,"><style>{CSS}</style></head><body><header><b>secsearch</b>{nav}
<span class="muted">BM25 over S&amp;P 500 10-K filings, no LLMs</span></header><main>{body}</main></body></html>""")


def _options(values, selected, blank: str) -> str:
    out = [f'<option value="">{escape(blank)}</option>']
    for value, label in values:
        sel = " selected" if str(value) == str(selected or "") else ""
        out.append(f'<option value="{escape(str(value))}"{sel}>{escape(str(label))}</option>')
    return "".join(out)


def highlighted(text: str, spans: list[tuple[int, int]], start: int, end: int) -> str:
    """text[start:end], HTML-escaped, with the spans wrapped in <mark>."""
    out, pos = [], start
    for s, e in spans:
        if s < pos or e > end:
            continue
        out += [escape(text[pos:s]), "<mark>", escape(text[s:e]), "</mark>"]
        pos = e
    out.append(escape(text[pos:end]))
    return ("… " if start > 0 else "") + " ".join("".join(out).split()) + (" …" if end < len(text) else "")


def _inline(runs: list[tuple[str, str]]) -> str:
    tags = {"=": "{}", "-": "<del>{}</del>", "+": "<ins>{}</ins>"}
    return " ".join(tags[op].format(escape(words)) for op, words in runs)


def create_app(data_dir: Path) -> FastAPI:
    index = Index.load(data_dir)
    scorer = BM25(index)
    sectors = sorted({c["sector"] for c in index.chunks if c["sector"]})
    years = sorted({c["fiscal_year"] for c in index.chunks}, reverse=True)
    companies = sorted({(c["ticker"], c["company"]) for c in index.chunks})
    app = FastAPI(title="secsearch", docs_url="/api/docs", redoc_url=None)

    def run_search(q: str, sector: str, year: str, section: str, ticker: str, k: int) -> list[srch.Hit]:
        filters = srch.Filters(sector=sector or None, years=(int(year),) if year else (),
                               sections=(section,) if section else (), tickers=(ticker,) if ticker else ())
        try:
            return srch.search(scorer, q, filters, k=k)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    def run_diff(ticker: str, old: int | None, new: int | None) -> yoy.SectionDiff:
        try:
            return yoy.diff_years(data_dir, ticker, old, new)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/", response_class=HTMLResponse)
    def search_page(q: str = "", sector: str = "", year: str = "", section: str = "", ticker: str = "",
                    k: int = Query(10, ge=1, le=50)) -> HTMLResponse:
        form = f"""<form action="/" method="get">
<input name="q" value="{escape(q)}" placeholder="Search 10-K filings, e.g. tariffs on imports from China" autofocus>
<select name="sector">{_options([(s, s) for s in sectors], sector, "All sectors")}</select>
<select name="year">{_options([(y, f"FY{y}") for y in years], year, "All years")}</select>
<select name="section">{_options([(i, f"Item {i} {ITEM_TITLES[i]}") for i in TARGET_ITEMS], section,
                                 "All sections")}</select>
<select name="ticker">{_options([(t, f"{t} {c}") for t, c in companies], ticker, "All companies")}</select>
<button>Search</button></form>"""
        if not q.strip():
            links = " ".join(f'<a href="/?{urlencode({"q": e})}">{escape(e)}</a>' for e in EXAMPLES)
            return _page("secsearch", "search", form + f'<p class="examples muted">Try: {links}</p>'
                         f'<p class="muted">{index.n_docs:,} passages from {len(companies)} companies, '
                         f'fiscal years {years[-1]}–{years[0]}.</p>')
        try:
            hits = run_search(q, sector, year, section, ticker, k)
        except HTTPException as exc:
            return _page("secsearch", "search", form + f'<p class="del line">{escape(exc.detail)}</p>')
        if not hits:
            return _page(q, "search", form + "<p>No matches: every word is a stopword, unknown, or filtered out.</p>")
        cards = []
        for n, h in enumerate(hits, 1):
            c = h.chunk
            spans = srch.highlight_spans(c["text"], q)
            start, end = srch.snippet(c["text"], spans)
            years_also = ", ".join(f"FY{d['fiscal_year']}" for d in h.duplicates)
            twins = f" · near-identical in {years_also}" if years_also else ""
            cards.append(f"""<div class="hit"><div class="meta">{n}. <b>{escape(c["ticker"])}</b> {escape(c["company"] or "")}
· {escape(c["sector"] or "-")} · <b>FY{c["fiscal_year"]}</b> · Item {escape(c["item"])} {escape(c["item_title"])}
· score {h.score:.2f}{twins}</div><div>{highlighted(c["text"], spans, start, end)}</div>
<div class="meta" style="margin:6px 0 0"><a href="{escape(c["document_url"])}">filing on sec.gov</a>
· filed {escape(c["filing_date"])}</div></div>""")
        return _page(q, "search", form + "".join(cards))

    @app.get("/diff", response_class=HTMLResponse)
    def diff_page(ticker: str = "", old: str = Query("", alias="from"), new: str = Query("", alias="to"),
                  limit: int = Query(100, ge=1, le=2000)) -> HTMLResponse:
        form = f"""<form action="/diff" method="get">
<select name="ticker">{_options([(t, f"{t} {c}") for t, c in companies], ticker, "Choose a company")}</select>
<select name="from">{_options([(y, f"from FY{y}") for y in years], old, "from: previous year")}</select>
<select name="to">{_options([(y, f"to FY{y}") for y in years], new, "to: latest year")}</select>
<button>Compare Risk Factors</button></form>"""
        if not ticker:
            return _page("Risk Factors diff", "diff", form + '<p class="muted">New, removed and changed paragraphs '
                         "of Item 1A between two annual reports, with the words that changed.</p>")
        try:
            d = run_diff(ticker, int(old) if old else None, int(new) if new else None)
        except HTTPException as exc:
            return _page("Risk Factors diff", "diff", form + f'<p class="del line">{escape(exc.detail)}</p>')
        o, n = d.old_meta, d.new_meta
        body = [form, f"""<h2>{escape(d.ticker)} · {escape(n.get("company") or "")} · Item 1A Risk Factors:
FY{o["fiscal_year"]} → FY{n["fiscal_year"]}</h2>
<div class="summary"><span class="add">{len(d.of("added"))} new</span><span class="del">{len(d.of("removed"))}
removed</span><span>{len(d.of("changed"))} changed</span><span>{d.unchanged} unchanged</span>
<span>{d.restructured} only split, merged or moved</span><span>{d.years_only} only the year rolled forward</span></div>
<p class="muted"><a href="{escape(o["document_url"])}">FY{o["fiscal_year"]} filing</a> (filed {escape(o["filing_date"])})
· <a href="{escape(n["document_url"])}">FY{n["fiscal_year"]} filing</a> (filed {escape(n["filing_date"])})</p>"""]

        def section(anchor: str, title: str, changes: list, render) -> None:
            if not changes:
                return
            shown = changes[:limit]
            more = f" (first {limit})" if len(changes) > limit else ""
            body.append(f'<h2 id="{anchor}">{title}: {len(changes)}{more}</h2>')
            heading = None
            for c in shown:
                if c.heading != heading:
                    heading = c.heading
                    body.append(f"<h3>{escape(heading or 'No heading')}</h3>")
                body.append(f'<div class="change">{render(c)}</div>')

        section("new", "New paragraphs", d.of("added"), lambda c: f'<div class="line add">{escape(c.new.text)}</div>')
        section("removed", "Removed paragraphs", d.of("removed"), lambda c: f'<div class="line del">{escape(c.old.text)}</div>')

        def changed(c) -> str:
            note = ("paragraph split, merged or moved" if c.old is None or c.new is None
                    else f"similarity {c.similarity:.2f}")
            lines = [f'<div class="meta">{note}</div>']
            for a, b in c.edits:
                if a is None:
                    lines.append(f'<div class="line add">+ {escape(b)}</div>')
                elif b is None:
                    lines.append(f'<div class="line del">− {escape(a)}</div>')
                else:
                    lines.append(f'<div class="line">{_inline(yoy.word_diff(a, b))}</div>')
            return "".join(lines)
        section("changed", "Changed paragraphs, most changed first", d.of("changed"), changed)
        return _page(f"{d.ticker} Risk Factors diff", "diff", "".join(body))

    @app.get("/api/search")
    def api_search(q: str, sector: str = "", year: str = "", section: str = "", ticker: str = "",
                   k: int = Query(10, ge=1, le=50)) -> dict:
        hits = run_search(q, sector, year, section, ticker, k)
        keep = ("id", "ticker", "company", "sector", "fiscal_year", "filing_date", "item", "item_title",
                "accession", "document_url", "text")
        return {"query": q, "results": [
            {**{f: h.chunk.get(f) for f in keep}, "score": round(h.score, 4),
             "highlights": srch.highlight_spans(h.chunk["text"], q),
             "near_identical_in": [d["fiscal_year"] for d in h.duplicates]} for h in hits]}

    @app.get("/api/diff")
    def api_diff(ticker: str, old: int | None = Query(None, alias="from"),
                 new: int | None = Query(None, alias="to")) -> dict:
        d = run_diff(ticker, old, new)

        def para(p):
            return None if p is None else {"heading": p.heading, "text": p.text}
        return {"ticker": d.ticker, "item": d.item, "from": d.old_meta["fiscal_year"],
                "to": d.new_meta["fiscal_year"], "unchanged": d.unchanged, "restructured": d.restructured,
                "years_only": d.years_only,
                "changes": [{"kind": c.kind, "old": para(c.old), "new": para(c.new),
                             "similarity": round(c.similarity, 3),
                             "edits": [{"old": a, "new": b} for a, b in c.edits]} for c in d.changes]}

    return app
