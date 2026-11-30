import json

import pytest

from secsearch import companies as cos
from tests.conftest import FIXTURES


@pytest.fixture
def sp500():
    return cos.parse_sp500_table((FIXTURES / "sp500_wiki.html").read_text())


@pytest.fixture
def sec_tickers():
    return cos.parse_sec_tickers(json.loads((FIXTURES / "company_tickers.json").read_text()))


def test_parse_reads_only_the_constituents_table(sp500):
    assert [c.ticker for c in sp500] == ["MMM", "BRK-B", "GOOG", "GOOGL"]
    mmm = sp500[0]
    assert (mmm.name, mmm.sector, mmm.sub_industry, mmm.cik) == ("3M", "Industrials", "Industrial Conglomerates",
                                                                 66740)
    assert sp500[2].sub_industry == "Interactive Media & Services"
    assert sp500[2].name == "Alphabet Inc. (Class C)"


def test_missing_cik_is_filled_from_sec(sp500, sec_tickers):
    assert sp500[1].cik is None
    filled = cos.fill_missing_ciks(sp500, sec_tickers)
    assert filled[1].cik == 1067983


def test_dedupe_by_cik_keeps_one_alphabet(sp500, sec_tickers):
    out = cos.dedupe_by_cik(cos.fill_missing_ciks(sp500, sec_tickers))
    assert [c.ticker for c in out] == ["MMM", "BRK-B", "GOOG"]


def test_resolve_normalizes_and_falls_back(sp500, sec_tickers):
    out = cos.resolve(["brk.b", "GOOGL", "TST"], sp500, sec_tickers)
    assert [(c.ticker, c.cik, c.sector) for c in out] == [
        ("BRK-B", 1067983, "Financials"),
        ("GOOGL", 1652044, "Communication Services"),
        ("TST", 1234567, None),
    ]
    with pytest.raises(ValueError, match="Unknown ticker"):
        cos.resolve(["NOPE"], sp500, sec_tickers)


def test_load_sp500_caches_parsed_table(make_client, tmp_path):
    client, session = make_client({cos.WIKI_SP500_URL: FIXTURES / "sp500_wiki.html"})
    first = cos.load_sp500(client, tmp_path)
    second = cos.load_sp500(client, tmp_path)
    assert first == second and len(first) == 4
    assert len(session.calls) == 1


def test_missing_table_raises():
    with pytest.raises(ValueError):
        cos.parse_sp500_table("<html><table id='other'></table></html>")


def test_default_tickers_are_30_unique():
    assert len(cos.DEFAULT_TICKERS) == 30 == len(set(cos.DEFAULT_TICKERS))


def test_cli_download_without_user_agent_exits_cleanly(monkeypatch, tmp_path, capsys):
    from secsearch.cli import main

    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert main(["download", "--data-dir", str(tmp_path)]) == 2
    assert "SEC_USER_AGENT" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
