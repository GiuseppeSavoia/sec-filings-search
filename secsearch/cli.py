"""Command line interface: `secsearch <command> ...` (or `python -m secsearch`)."""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from secsearch import companies as cos
from secsearch import chunk, edgar, evaluate, parse
from secsearch import diff as yoy
from secsearch import search as srch
from secsearch.index import BM25, Index, StaleIndex, build_index
from secsearch.http import PROJECT_USER_AGENT, MissingUserAgent, RateLimitedClient


def _download(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    try:
        sec = RateLimitedClient()
    except MissingUserAgent as exc:
        print(exc, file=sys.stderr)
        return 2
    wiki = RateLimitedClient(user_agent=PROJECT_USER_AGENT, max_per_second=1)
    sp500 = cos.load_sp500(wiki, data_dir)
    sec_tickers = cos.load_sec_tickers(sec, data_dir)
    manifest = edgar.read_manifest(Path(args.manifest)) if args.manifest else None
    if args.all:
        selected = cos.dedupe_by_cik(cos.fill_missing_ciks(sp500, sec_tickers))
    else:
        tickers = (sorted(manifest) if manifest else
                   args.tickers.split(",") if args.tickers else cos.DEFAULT_TICKERS)
        try:
            selected = cos.resolve(tickers, sp500, sec_tickers)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2

    def progress(i: int, total: int, company: cos.Company, filings: list[dict]) -> None:
        years = sorted(f["fiscal_year"] for f in filings)
        span = f"FY{years[0]}-FY{years[-1]}" if years else "none"
        print(f"[{i:>3}/{total}] {company.ticker:<6} {len(filings)} filings ({span})", flush=True)

    max_age = 0 if args.refresh else edgar.SUBMISSIONS_MAX_AGE_DAYS
    result = edgar.download_all(sec, selected, args.years, data_dir, max_age, progress, manifest)
    total = sum(len(v) for v in result.values())
    failed = [t for t, v in result.items() if not v]
    expected = {t: len(manifest[t]) for t in manifest} if manifest else dict.fromkeys(result, args.years)
    short = [f"{t} ({len(v)})" for t, v in result.items() if 0 < len(v) < expected[t]]
    print(f"{total} filings for {len(result) - len(failed)} companies in {data_dir / 'raw'}")
    if short:  # often a new registrant: its older 10-Ks may sit under a predecessor CIK
        print(f"Fewer filings than expected: {', '.join(short)}", file=sys.stderr)
    if failed:
        print(f"No filings for: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


def _parse(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if not parse.raw_sidecars(data_dir):
        print(f"No downloaded filings in {data_dir / 'raw'}: run `secsearch download` first", file=sys.stderr)
        return 2

    def progress(i: int, total: int, record: dict | None, error: str | None) -> None:
        if error or i == total or i % 25 == 0:
            print(f"[{i:>4}/{total}] {'FAILED ' + error if error else 'parsed'}", flush=True)

    records = parse.parse_corpus(data_dir, workers=args.workers, force=args.force, progress=progress)
    print(f"\n{'Item':<5} {'by Item':>8} {'by title':>9} {'pointer':>8} {'missing':>8}")
    for item, c in parse.coverage(records).items():
        print(f"{item:<5} {c['item']:>8} {c['title']:>9} {c['by_reference']:>8} {c['missing']:>8}")
    print(f"{len(records)} filings parsed into {data_dir / 'sections'}")
    return 0 if len(records) == len(parse.raw_sidecars(data_dir)) else 1


def _chunk(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if not any((data_dir / "sections").glob("*/*.json")):
        print(f"No parsed filings in {data_dir / 'sections'}: run `secsearch parse` first", file=sys.stderr)
        return 2
    try:
        s = chunk.build_chunks(data_dir)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"{s['chunks']} chunks from {s['filings']} filings in {data_dir / 'chunks.jsonl'}")
    print(f"words: median {s['words_median']}, max {s['words_max']}; under {chunk.MIN_WORDS}: {s['under_min']}, "
          f"over {chunk.MAX_WORDS}: {s['over_max']}; distinct texts: {s['distinct_texts']}")
    return 0


def _index(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if not (data_dir / "chunks.jsonl").exists():
        print(f"No {data_dir / 'chunks.jsonl'}: run `secsearch chunk` first", file=sys.stderr)
        return 2
    started = time.perf_counter()
    index = build_index(data_dir)
    print(f"Indexed {index.n_docs} chunks, {len(index.vocab)} terms, {index.doc_len.mean():.0f} terms per chunk "
          f"on average, in {time.perf_counter() - started:.1f}s ({data_dir / 'index'})")
    return 0


def _bold(text: str, spans: list[tuple[int, int]], offset: int, on: bool) -> str:
    if not on:
        return text
    out, pos = [], 0
    for s, e in spans:
        s, e = s - offset, e - offset
        if s < pos or e > len(text):
            continue
        out += [text[pos:s], "\033[1m", text[s:e], "\033[0m"]
        pos = e
    return "".join(out) + text[pos:]


def _search(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    try:
        index = Index.load(data_dir)
        filters = srch.Filters(sector=args.sector, years=tuple(args.year), sections=tuple(args.section),
                               tickers=tuple(args.ticker))
        hits = srch.search(BM25(index), args.query, filters, k=args.k, group=not args.no_group)
    except (StaleIndex, FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    if not hits:
        print("No matches (all query words are stopwords, unknown, or filtered out).")
        return 0
    color = sys.stdout.isatty()
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        print(f"{n:>2}. {c['ticker']} | {c['company']} | {c['sector'] or '-'} | FY{c['fiscal_year']} | "
              f"Item {c['item']} {c['item_title']} | score {hit.score:.2f}")
        if hit.duplicates:
            years = ", ".join(f"FY{d['fiscal_year']}" for d in hit.duplicates)
            print(f"    near-identical passage also in {years}")
        text = c["text"]
        spans = srch.highlight_spans(text, args.query)
        start, end = (0, len(text)) if args.full else srch.snippet(text, spans)
        body = " ".join(_bold(text[start:end], spans, start, color).split())
        print(f"    {'... ' if start else ''}{body}{' ...' if end < len(text) else ''}")
        print(f"    {c['document_url']}\n")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    try:
        index = Index.load(Path(args.data_dir))
        queries = evaluate.load_queries(Path(args.queries), index)
    except (StaleIndex, FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    text = evaluate.report(index, queries)
    if args.output:
        Path(args.output).write_text("<!-- generated by `secsearch evaluate`; do not edit -->\n" + text)
    if args.readme:
        try:
            evaluate.update_readme(Path(args.readme), text)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
    print(text, end="")
    return 0


def _build(args: argparse.Namespace) -> int:
    """download -> parse -> chunk -> index, stopping at the first step that cannot go on."""
    for name, step in (("download", _download), ("parse", _parse), ("chunk", _chunk), ("index", _index)):
        print(f"\n== {name} ==", flush=True)
        code = step(args)
        if code == 2 or (code == 1 and name != "download"):     # a company without filings is not fatal
            print(f"stopped at `{name}`", file=sys.stderr)
            return code
    return 0


def _freeze(args: argparse.Namespace) -> int:
    rows = edgar.write_manifest(Path(args.data_dir), Path(args.output))
    print(f"{len(rows)} filings of {len({r['ticker'] for r in rows})} companies pinned in {args.output}")
    return 0 if rows else 2


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from secsearch.web import create_app
    except ImportError:
        print("the web page needs the [web] extra: pip install -e '.[web]'", file=sys.stderr)
        return 2
    try:
        app = create_app(Path(args.data_dir))
    except (StaleIndex, FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"Serving on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _paint(text: str, code: str, on: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if on else text


def _inline(runs: list[tuple[str, str]], color: bool) -> str:
    """Word-level edits in one line: removed words in red and added in green, or [-...-] and {+...+}."""
    parts = []
    for op, words in runs:
        if op == "=":
            parts.append(words)
        elif color:
            parts.append(_paint(words, "31;9" if op == "-" else "32", True))
        else:
            parts.append(f"[-{words}-]" if op == "-" else f"{{+{words}+}}")
    return " ".join(parts)


def _diff(args: argparse.Namespace) -> int:
    try:
        item = srch.resolve_section(args.section)
        d = yoy.diff_years(Path(args.data_dir), args.ticker, args.old, args.new, item)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    color = sys.stdout.isatty()
    o, n = d.old_meta, d.new_meta
    print(f"{d.ticker} | {n.get('company')} | Item {item} {parse.ITEM_TITLES[item]}: "
          f"FY{o['fiscal_year']} (filed {o['filing_date']}) -> FY{n['fiscal_year']} (filed {n['filing_date']})")
    print(f"{len(d.of('added'))} new, {len(d.of('removed'))} removed, {len(d.of('changed'))} changed paragraphs; "
          f"{d.unchanged} unchanged, {d.restructured} only split, merged or moved, "
          f"{d.years_only} with only the year rolled forward")
    print(f"old: {o['document_url']}\nnew: {n['document_url']}")
    if args.summary:
        return 0
    limit = args.max or None

    def block(title: str, changes: list, show) -> None:
        if not changes:
            return
        more = f", first {limit}" if limit and len(changes) > limit else ""
        print(f"\n=== {title} ({len(changes)}{more}) ===")
        heading = None
        for c in changes[:limit]:
            if c.heading != heading:
                heading = c.heading
                print(f"\n[{heading or 'no heading'}]")
            show(c)

    block("NEW", d.of("added"), lambda c: print(_paint("+ " + c.new.text, "32", color)))
    block("REMOVED", d.of("removed"), lambda c: print(_paint("- " + c.old.text, "31", color)))

    def changed(c) -> None:
        if c.old is None or c.new is None:
            print("  ~ paragraph split, merged or moved; sentences that changed:")
        else:
            print(f"  ~ similarity {c.similarity:.2f}")
        for old, new in c.edits:
            if old is None:
                print(_paint("  + " + new, "32", color))
            elif new is None:
                print(_paint("  - " + old, "31", color))
            else:                                                          # a rewording
                print("  ~ " + _inline(yoy.word_diff(old, new), color))
    block("CHANGED, most changed first", d.of("changed"), changed)
    return 0


def _years(value: str) -> list[int]:
    try:
        return [int(v) for v in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a year or comma-separated years: {value!r}") from None


def _flatten(values: list[list]) -> list:
    return [v for group in values or [] for v in group]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="secsearch", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    def download_options(d: argparse.ArgumentParser) -> None:
        who = d.add_mutually_exclusive_group()
        who.add_argument("--tickers", help="comma-separated tickers (default: a 30-company starter set)")
        who.add_argument("--all", action="store_true", help="every S&P 500 company")
        who.add_argument("--manifest", help="exactly the filings pinned in this file (see `secsearch freeze`)")
        d.add_argument("--years", type=int, default=3, help="latest N annual reports per company (default 3)")
        d.add_argument("--data-dir", default="data", help="data folder (default ./data)")
        d.add_argument("--refresh", action="store_true", help="re-read filing histories even if cached")

    d = sub.add_parser("download", help="download 10-K filings from SEC EDGAR (needs SEC_USER_AGENT)")
    download_options(d)
    d.set_defaults(func=_download)

    b = sub.add_parser("build", help="download, parse, chunk and index in one go (needs SEC_USER_AGENT)")
    download_options(b)
    b.add_argument("--workers", type=int, default=None, help="parallel parsing processes (default: CPUs, max 8)")
    b.add_argument("--force", action="store_true", help="re-parse filings already parsed")
    b.set_defaults(func=_build)

    f = sub.add_parser("freeze", help="pin the downloaded filings to a manifest, to rebuild the same corpus later")
    f.add_argument("--output", default="filings.lock.json", help="manifest file (default filings.lock.json)")
    f.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    f.set_defaults(func=_freeze)

    s = sub.add_parser("parse", help="split downloaded 10-Ks into sections (Items 1, 1A, 7, 7A)")
    s.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    s.add_argument("--workers", type=int, default=None, help="parallel processes (default: CPUs, max 8)")
    s.add_argument("--force", action="store_true", help="re-parse filings already parsed")
    s.set_defaults(func=_parse)

    c = sub.add_parser("chunk", help="split parsed sections into ~200-400 word passages (data/chunks.jsonl)")
    c.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    c.set_defaults(func=_chunk)

    i = sub.add_parser("index", help="build the BM25 index of data/chunks.jsonl (data/index/)")
    i.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    i.set_defaults(func=_index)

    q = sub.add_parser("search", help="search the indexed filings (BM25)")
    q.add_argument("query", help='words to search for, e.g. "debt covenant"')
    q.add_argument("--sector", help='GICS sector, e.g. Energy or "Information Technology" (any unique part)')
    q.add_argument("--year", type=_years, action="append", help="fiscal year(s), e.g. 2025 or 2024,2025")
    q.add_argument("--section", type=lambda v: v.split(","), action="append",
                   help="1, 1A, 7, 7A or business, risk, mdna, market-risk (comma-separated)")
    q.add_argument("--ticker", type=lambda v: v.split(","), action="append", help="ticker(s), comma-separated")
    q.add_argument("-k", type=int, default=10, help="number of results (default 10)")
    q.add_argument("--full", action="store_true", help="print whole passages instead of snippets")
    q.add_argument("--no-group", action="store_true", help="do not group near-identical passages across years")
    q.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    q.set_defaults(func=_search)

    y = sub.add_parser("diff", help="year-over-year changes in a company's Risk Factors (new, removed, changed)")
    y.add_argument("ticker", help="company ticker, e.g. NVDA")
    y.add_argument("--from", dest="old", type=int, help="older fiscal year (default: the one before --to)")
    y.add_argument("--to", dest="new", type=int, help="newer fiscal year (default: the latest)")
    y.add_argument("--section", default="1A", help="section to compare (default 1A, Risk Factors)")
    y.add_argument("--max", type=int, default=0, help="show at most N paragraphs per category (default all)")
    y.add_argument("--summary", action="store_true", help="print only the counts")
    y.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    y.set_defaults(func=_diff)

    w = sub.add_parser("serve", help="web page for search and year-over-year diffs (needs the [web] extra)")
    w.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    w.add_argument("--port", type=int, default=8000, help="port (default 8000)")
    w.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    w.set_defaults(func=_serve)

    e = sub.add_parser("evaluate", help="recall@10 and MRR of BM25 and TF-IDF on the hand-labelled queries")
    e.add_argument("--queries", default="eval/queries.json", help="labelled queries (default eval/queries.json)")
    e.add_argument("--output", default="eval/results.md", help="Markdown report to write ('' to skip)")
    e.add_argument("--readme", default="", help="also replace the summary table between the eval markers of "
                                               "this file (e.g. README.md)")
    e.add_argument("--data-dir", default="data", help="data folder (default ./data)")
    e.set_defaults(func=_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("year", "section", "ticker"):
        if args.command == "search":
            setattr(args, name, _flatten(getattr(args, name)))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
