import json
import math

import numpy as np
import pytest

from secsearch.index import BM25, Index, StaleIndex, build_index


def make_chunk(n: int, text: str, ticker: str = "TST", sector: str | None = "Energy", year: int = 2024,
               item: str = "1A") -> dict:
    return {"id": f"acc-{year}-{ticker}:{item}:{n:03d}", "ticker": ticker, "company": f"{ticker} Inc.",
            "sector": sector, "fiscal_year": year, "item": item, "item_title": "Risk Factors",
            "document_url": f"https://example.test/{ticker}/{year}.htm", "text": text}


DOCS = ["debt covenant debt", "covenant waiver", "tariff tariff china", "revenue growth"]


@pytest.fixture
def index():
    return Index.build([make_chunk(i, t) for i, t in enumerate(DOCS)])


def test_term_frequency_matrix(index):
    assert index.tf.shape == (4, 7)
    assert index.doc_len.tolist() == [3, 2, 3, 2]
    debt = index.term_ids["debt"]
    assert index.tf[0, debt] == 2 and index.df[debt] == 1
    assert index.df[index.term_ids["covenant"]] == 2


def test_bm25_matches_the_formula_by_hand(index):
    k1, b, n, avg_len = 1.2, 0.75, 4, 10 / 4
    scores = BM25(index).scores(["debt"])
    idf = math.log(1 + (n - 1 + 0.5) / (1 + 0.5))
    tf, length = 2, 3
    expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_len))
    assert scores[0] == pytest.approx(expected)                       # = 1.5674...
    assert scores[1:].tolist() == [0, 0, 0]

    both = BM25(index).scores(["debt", "covenant"])
    idf_cov = math.log(1 + (n - 2 + 0.5) / (2 + 0.5))
    cov_d1 = idf_cov * 1 * (k1 + 1) / (1 + k1 * (1 - b + b * 2 / avg_len))
    assert both[1] == pytest.approx(cov_d1)
    assert both[0] > scores[0]                                        # second term adds to d0


def test_repeated_query_term_counts_twice_and_unknown_terms_are_ignored(index):
    bm25 = BM25(index)
    assert bm25.scores(["debt", "debt"])[0] == pytest.approx(2 * bm25.scores(["debt"])[0])
    assert bm25.scores(["unknown"]).tolist() == [0, 0, 0, 0]
    assert bm25.scores([]).tolist() == [0, 0, 0, 0]


def test_idf_stays_positive_for_a_term_in_every_chunk():
    idx = Index.build([make_chunk(i, f"risk {w}") for i, w in enumerate(["debt", "tariff", "china"])])
    bm25 = BM25(idx)
    assert (bm25.idf > 0).all()
    assert (bm25.scores(["risk"]) > 0).all()


def test_b_zero_ignores_length(index):
    bm25 = BM25(index, k1=1.2, b=0)
    s = bm25.scores(["covenant"])
    assert s[0] == pytest.approx(s[1])                                # same tf, different lengths


def write_chunks(data_dir, chunks):
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))


def test_save_load_roundtrip_and_stale_detection(tmp_path):
    chunks = [make_chunk(i, t) for i, t in enumerate(DOCS)]
    with pytest.raises(StaleIndex, match="secsearch index"):
        Index.load(tmp_path)
    write_chunks(tmp_path, chunks)
    built = build_index(tmp_path)
    loaded = Index.load(tmp_path)
    assert loaded.vocab == built.vocab and (loaded.tf != built.tf).nnz == 0
    assert np.allclose(BM25(loaded).scores(["debt"]), BM25(built).scores(["debt"]))

    write_chunks(tmp_path, chunks[::-1])                              # rows would no longer line up
    with pytest.raises(StaleIndex, match="changed"):
        Index.load(tmp_path)
