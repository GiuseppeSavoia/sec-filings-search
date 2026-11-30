import json

import pytest

from secsearch import edgar
from secsearch.companies import Company
from secsearch.http import HttpError
from tests.conftest import FIXTURES

CIK = 1234567
COMPANY = Company("TST", "Test Co", "Industrials", "Widgets", CIK)
MAIN_URL = edgar.SUBMISSIONS_URL.format(cik=CIK)
PAGE_URL = edgar.SUBMISSIONS_PAGE_URL.format(name="CIK0001234567-submissions-001.json")


def doc_url(accession: str, doc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{CIK}/{accession.replace('-', '')}/{doc}"


@pytest.fixture
def routes():
    return {
        MAIN_URL: FIXTURES / "submissions_main.json",
        PAGE_URL: FIXTURES / "submissions_page.json",
        doc_url("0001234567-25-000010", "tst-20241231.htm"): FIXTURES / "tenk_ixbrl.htm",
        doc_url("0001234567-24-000010", "tst-20231231.htm"): b"<html><p>No inline XBRL here.</p></html>",
        doc_url("0001234567-23-000010", "tst-20221231.htm"): b"<html><p>2022 report</p></html>",
    }


def recent_filings():
    main = json.loads((FIXTURES / "submissions_main.json").read_text())
    return edgar.filings_from_block(main["filings"]["recent"])


def test_select_excludes_amendments_and_other_forms():
    chosen = edgar.select_annual_reports(recent_filings(), 5)
    assert [(f.accession, f.form) for f in chosen] == [("0001234567-25-000010", "10-K"),
                                                       ("0001234567-24-000010", "10-K")]


def test_select_excludes_transition_reports_and_keeps_latest_per_period():
    page = edgar.filings_from_block(json.loads((FIXTURES / "submissions_page.json").read_text()))
    refiled = edgar.Filing("0001234567-23-000099", "10-K", "2023-03-30", "2022-12-31", "tst-refiled.htm")
    chosen = edgar.select_annual_reports(page + [refiled], 5)
    assert [f.accession for f in chosen] == ["0001234567-23-000099", "0001234567-22-000010"]


def test_list_uses_recent_only_when_enough(make_client, routes, tmp_path):
    client, session = make_client(routes)
    out = edgar.list_annual_reports(client, CIK, 2, tmp_path)
    assert [f.report_date for f in out] == ["2024-12-31", "2023-12-31"]
    assert session.calls == [MAIN_URL]


def test_list_follows_older_pages(make_client, routes, tmp_path):
    client, session = make_client(routes)
    out = edgar.list_annual_reports(client, CIK, 4, tmp_path)
    assert [f.report_date for f in out] == ["2024-12-31", "2023-12-31", "2022-12-31", "2021-12-31"]
    assert session.calls == [MAIN_URL, PAGE_URL]


def test_fiscal_year_from_dei():
    assert edgar.fiscal_year_from_document((FIXTURES / "tenk_ixbrl.htm").read_bytes()) == 2024
    assert edgar.fiscal_year_from_document(b"<html>no xbrl</html>") is None


@pytest.mark.parametrize("period, year", [
    ("2024-12-31", 2024),
    ("2025-01-31", 2025),   # January year end (e.g. Walmart, NVIDIA): fiscal year of the end date
    ("2021-01-02", 2020),   # 52/53-week year ending in the first days of January
    ("2024-09-28", 2024),
])
def test_fiscal_year_from_period(period, year):
    assert edgar.fiscal_year_from_period(period) == year


def test_download_company_writes_docs_and_sidecars(make_client, routes, tmp_path):
    client, session = make_client(routes)
    metas = edgar.download_company(client, COMPANY, 3, tmp_path)
    assert [(m["fiscal_year"], m["fiscal_year_source"]) for m in metas] == [(2024, "dei"), (2023, "period"),
                                                                            (2022, "period")]
    m = metas[0]
    assert m["document_url"] == doc_url("0001234567-25-000010", "tst-20241231.htm")
    assert m["filing_index_url"].endswith("/000123456725000010/0001234567-25-000010-index.htm")
    assert (m["ticker"], m["sector"], m["period_of_report"], m["filing_date"]) == ("TST", "Industrials",
                                                                                 "2024-12-31", "2025-02-20")
    folder = tmp_path / "raw" / "TST"
    assert (folder / "0001234567-25-000010.htm").read_bytes() == (FIXTURES / "tenk_ixbrl.htm").read_bytes()
    assert json.loads((folder / "0001234567-25-000010.json").read_text()) == m

    calls = len(session.calls)
    assert edgar.download_company(client, COMPANY, 3, tmp_path) == metas
    assert len(session.calls) == calls          # everything served from disk


def test_document_without_sidecar_is_not_cached(make_client, routes, tmp_path):
    client, session = make_client(routes)
    f = edgar.select_annual_reports(recent_filings(), 1)[0]
    doc_path, meta_path = edgar.local_paths(tmp_path / "raw", COMPANY, f)
    doc_path.parent.mkdir(parents=True)
    doc_path.write_bytes(b"leftover")
    edgar.download_filing(client, COMPANY, f, tmp_path / "raw")
    assert meta_path.exists()
    assert session.calls == []     # the document itself was on disk: only the sidecar was missing


def test_stale_sidecar_is_rebuilt_from_disk(make_client, routes, tmp_path):
    client, session = make_client(routes)
    f = edgar.select_annual_reports(recent_filings(), 1)[0]
    doc_path, meta_path = edgar.local_paths(tmp_path / "raw", COMPANY, f)
    doc_path.parent.mkdir(parents=True)
    doc_path.write_bytes((FIXTURES / "tenk_ixbrl.htm").read_bytes())
    meta_path.write_text(json.dumps({"ticker": "TST"}))          # old schema, no version
    meta = edgar.download_filing(client, COMPANY, f, tmp_path / "raw")
    assert meta["meta_version"] == edgar.META_VERSION and meta["filer_cik"] == CIK
    assert json.loads(meta_path.read_text()) == meta
    assert session.calls == []


def test_download_all_skips_failing_company(make_client, routes, tmp_path):
    client, _ = make_client(routes)
    broken = Company("BAD", "Broken", None, None, 7654321)
    progress = []
    out = edgar.download_all(client, [broken, COMPANY], 1, tmp_path,
                             progress=lambda i, n, c, f: progress.append((i, n, c.ticker, len(f))))
    assert out["BAD"] == [] and len(out["TST"]) == 1
    assert progress == [(1, 2, "BAD", 0), (2, 2, "TST", 1)]


def test_predecessor_cik_fills_older_years(make_client, routes, tmp_path, monkeypatch):
    old_cik, acc = 7654321, "0007654321-21-000001"
    old = {"filings": {"recent": {"accessionNumber": [acc], "form": ["10-K"], "filingDate": ["2021-02-20"],
                                  "reportDate": ["2020-12-31"], "primaryDocument": ["old-2020.htm"]},
                       "files": []}}
    old_doc = f"https://www.sec.gov/Archives/edgar/data/{old_cik}/{acc.replace('-', '')}/old-2020.htm"
    routes[edgar.SUBMISSIONS_URL.format(cik=old_cik)] = json.dumps(old).encode()
    routes[old_doc] = b"<html>old filer</html>"
    routes[doc_url("0001234567-22-000010", "tst-20211231.htm")] = b"<html>2021</html>"
    monkeypatch.setitem(edgar.PREDECESSOR_CIKS, "TST", (old_cik,))
    client, _ = make_client(routes)
    metas = edgar.download_company(client, COMPANY, 5, tmp_path)
    assert [(m["fiscal_year"], m["filer_cik"]) for m in metas] == [
        (2024, CIK), (2023, CIK), (2022, CIK), (2021, CIK), (2020, old_cik)]
    assert metas[-1]["cik"] == CIK and metas[-1]["document_url"] == old_doc


def test_download_company_requires_cik(make_client, tmp_path):
    client, _ = make_client({})
    with pytest.raises(ValueError):
        edgar.download_company(client, Company("X", "X", None, None, None), 1, tmp_path)


def test_404_on_submissions_raises(make_client, tmp_path):
    client, _ = make_client({})
    with pytest.raises(HttpError):
        edgar.list_annual_reports(client, CIK, 1, tmp_path)


def test_manifest_pins_exact_filings(make_client, routes, tmp_path):
    client, _ = make_client(routes)
    edgar.download_company(client, COMPANY, 3, tmp_path)
    lock = tmp_path / "filings.lock.json"
    rows = edgar.write_manifest(tmp_path, lock)
    assert [(r["fiscal_year"], r["accession"]) for r in rows] == [
        (2022, "0001234567-23-000010"), (2023, "0001234567-24-000010"), (2024, "0001234567-25-000010")]
    assert edgar.read_manifest(lock) == {"TST": {r["accession"] for r in rows}}

    # a fresh folder gets exactly the pinned filings, even an older one that `--years 1` would skip
    pinned = {"TST": {"0001234567-23-000010"}}
    out = edgar.download_all(client, [COMPANY], 1, tmp_path / "fresh", manifest=pinned)
    assert [m["accession"] for m in out["TST"]] == ["0001234567-23-000010"]
    assert edgar.download_all(client, [COMPANY], 1, tmp_path / "none", manifest={})["TST"] == []
