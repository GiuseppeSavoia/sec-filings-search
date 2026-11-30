import pytest

from secsearch import cli
from secsearch.index import BM25, Index
from secsearch.search import Filters, highlight_spans, rank, search, snippet
from tests.test_index import make_chunk, write_chunks

BOILERPLATE = ("Our credit agreement contains financial covenants that limit our debt and require minimum "
               "interest coverage; a breach of these covenants could accelerate repayment of our borrowings "
               "and restrict dividends, acquisitions and capital spending over the coming years")


def corpus() -> list[dict]:
    chunks = [make_chunk(0, BOILERPLATE, year=y) for y in (2023, 2024, 2025)]            # repeated yearly
    chunks.append(make_chunk(1, BOILERPLATE, ticker="OTH", sector="Utilities"))             # other company
    chunks.append(make_chunk(2, "Debt covenant compliance is tested quarterly.", ticker="SML",
                             sector="Information Technology", item="7"))
    chunks.append(make_chunk(3, "Tariffs on imports from China raise our costs.", ticker="NOS", sector=None))
    return chunks


@pytest.fixture
def bm25():
    return BM25(Index.build(corpus()))


def label(hit) -> tuple:
    return hit.chunk["ticker"], hit.chunk["fiscal_year"]


def test_near_identical_passages_across_years_are_grouped(bm25):
    hits = search(bm25, "debt covenant")
    assert [label(h) for h in hits] == [("SML", 2024), ("TST", 2025), ("OTH", 2024)]
    tst = hits[1]
    assert [d["fiscal_year"] for d in tst.duplicates] == [2024, 2023]    # newest shown, others listed
    assert hits[2].duplicates == []                                      # same text, other company


def test_ungrouped_ranking_keeps_every_match_with_ties_by_id(bm25):
    ranked = rank(bm25, "debt covenant")
    assert len(ranked) == 5
    ids = [bm25.index.chunks[r]["id"] for r, _ in ranked]
    tied = ids[1:]                                                       # four copies of the same text
    assert tied == sorted(tied)
    assert [label(h) for h in search(bm25, "debt covenant", k=2, group=False)] == [("SML", 2024), ("TST", 2023)]


@pytest.mark.parametrize("filters, expected", [
    (Filters(sector="utilities"), [("OTH", 2024)]),
    (Filters(sector="tech"), [("SML", 2024)]),                           # unique part of a sector name
    (Filters(years=(2023,)), [("TST", 2023)]),
    (Filters(sections=("mdna",)), [("SML", 2024)]),
    (Filters(sections=("1a",), tickers=("tst",)), [("TST", 2025)]),
])
def test_filters(bm25, filters, expected):
    assert [label(h) for h in search(bm25, "debt covenant", filters)] == expected


def test_ticker_filter_accepts_class_dots():
    bm25 = BM25(Index.build([make_chunk(0, "insurance float", ticker="BRK-B"), make_chunk(1, "insurance")]))
    assert [label(h) for h in search(bm25, "insurance", Filters(tickers=("brk.b",)))] == [("BRK-B", 2024)]


def test_filter_is_applied_before_the_top_k(bm25):
    # unfiltered, the boilerplate copies fill the top results; filtered, k=1 still finds the only match
    assert label(search(bm25, "borrowings covenant", k=1)[0])[0] == "TST"
    assert [label(h) for h in search(bm25, "borrowings covenant", Filters(sector="Information Technology"), k=1)] \
        == [("SML", 2024)]


def test_bad_filter_values_list_the_valid_ones(bm25):
    with pytest.raises(ValueError, match="Energy, Information Technology, Utilities"):
        search(bm25, "debt", Filters(sector="Nope"))
    with pytest.raises(ValueError, match="ambiguous"):
        search(bm25, "debt", Filters(sector="i"))                       # matches several sectors
    with pytest.raises(ValueError, match="1, 1A, 7, 7A"):
        search(bm25, "debt", Filters(sections=("8",)))


def test_degenerate_queries_return_nothing(bm25):
    assert search(bm25, "the of and") == []
    assert search(bm25, "zzzunknown") == []
    assert search(bm25, "") == []


def test_highlight_uses_the_same_stemmer():
    text = "Breaches of our Covenants; the covenant tests."
    assert [text[s:e] for s, e in highlight_spans(text, "breach covenant")] == ["Breaches", "Covenants", "covenant"]


def test_snippet_centres_on_the_matches():
    words = [f"w{i}" for i in range(200)]
    words[150] = "tariff"
    text = " ".join(words)
    start, end = snippet(text, highlight_spans(text, "tariffs"), words=20)
    piece = text[start:end]
    assert piece.split()[:4] == ["w147", "w148", "w149", "tariff"] and len(piece.split()) == 20
    assert snippet("short text", [], words=20) == (0, 10)


# --- CLI -----------------------------------------------------------------------------------------------------

def test_cli_index_and_search(tmp_path, capsys):
    write_chunks(tmp_path, corpus())
    assert cli.main(["search", "debt", "--data-dir", str(tmp_path)]) == 2
    assert "secsearch index" in capsys.readouterr().err

    assert cli.main(["index", "--data-dir", str(tmp_path)]) == 0
    assert "Indexed 6 chunks" in capsys.readouterr().out

    assert cli.main(["search", "debt covenants", "--year", "2023,2025", "--section", "risk",
                     "--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith(" 1. TST | TST Inc. | Energy | FY2025 | Item 1A Risk Factors")
    assert "also in FY2023" in out and "https://example.test/TST/2025.htm" in out
    assert "\033[" not in out                                            # no colour when not a terminal

    assert cli.main(["search", "the", "--data-dir", str(tmp_path)]) == 0
    assert "No matches" in capsys.readouterr().out
    assert cli.main(["search", "debt", "--sector", "Nope", "--data-dir", str(tmp_path)]) == 2
    assert "unknown or ambiguous sector" in capsys.readouterr().err


def test_bold_marks_spans():
    assert cli._bold("a debt b", [(2, 6)], 0, True) == "a \033[1mdebt\033[0m b"
    assert cli._bold("a debt b", [(2, 6)], 0, False) == "a debt b"


def test_cli_build_runs_every_step(tmp_path, monkeypatch, capsys):
    import json

    from tests.conftest import FIXTURES

    def fake_download(args):                      # the network step is replaced by one fixture filing
        folder = tmp_path / "raw" / "TST"
        folder.mkdir(parents=True)
        (folder / "a-1.htm").write_bytes((FIXTURES / "tenk_standard.htm").read_bytes())
        meta = {"ticker": "TST", "company": "Test Co", "sector": "Energy", "fiscal_year": 2024,
                "filing_date": "2025-02-01", "accession": "a-1", "document_file": "a-1.htm",
                "document_url": "https://example.test/a-1.htm"}
        (folder / "a-1.json").write_text(json.dumps(meta))
        return 0

    monkeypatch.setattr(cli, "_download", fake_download)
    assert cli.main(["build", "--workers", "1", "--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.index("== download ==") < out.index("== parse ==") < out.index("== chunk ==") < out.index("== index ==")
    assert cli.main(["search", "widgets", "--data-dir", str(tmp_path)]) == 0
    assert "TST | Test Co | Energy | FY2024" in capsys.readouterr().out

    monkeypatch.setattr(cli, "_download", lambda args: 2)
    assert cli.main(["build", "--data-dir", str(tmp_path)]) == 2
    assert "stopped at `download`" in capsys.readouterr().err
