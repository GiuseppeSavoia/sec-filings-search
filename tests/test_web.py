import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from secsearch.index import build_index  # noqa: E402
from secsearch.web import create_app, highlighted  # noqa: E402
from tests.test_diff import NEW, OLD, write_sections  # noqa: E402
from tests.test_index import write_chunks  # noqa: E402
from tests.test_search import corpus  # noqa: E402


@pytest.fixture
def client(tmp_path):
    chunks = corpus()
    chunks.append({**chunks[-1], "id": "acc-2024-XSS:1A:000", "ticker": "XSS",
                   "text": "Tariffs <script>alert(1)</script> & duties"})
    for c in chunks:
        c.setdefault("filing_date", "2025-02-01")
    write_chunks(tmp_path, chunks)
    build_index(tmp_path)
    write_sections(tmp_path, 2024, OLD)
    write_sections(tmp_path, 2025, NEW)
    return TestClient(create_app(tmp_path))


def test_search_page(client):
    home = client.get("/")
    assert home.status_code == 200 and "Try:" in home.text and "All sectors" in home.text
    page = client.get("/", params={"q": "debt covenants", "section": "1A"})
    assert page.status_code == 200
    assert "<mark>covenants</mark>" in page.text and "near-identical in FY2024, FY2023" in page.text
    assert "https://example.test/TST/2025.htm" in page.text


def test_search_page_escapes_filing_text(client):
    page = client.get("/", params={"q": "tariffs"})
    assert "<script>alert(1)</script>" not in page.text and "&lt;script&gt;" in page.text


def test_bad_filters_and_empty_results_are_messages_not_errors(client):
    assert "unknown or ambiguous sector" in client.get("/", params={"q": "debt", "sector": "Nope"}).text
    assert "No matches" in client.get("/", params={"q": "the"}).text


def test_api_search(client):
    r = client.get("/api/search", params={"q": "debt covenant", "k": 2}).json()
    assert [x["ticker"] for x in r["results"]] == ["SML", "TST"]
    assert r["results"][1]["near_identical_in"] == [2024, 2023] and r["results"][0]["highlights"]
    assert client.get("/api/search", params={"q": "debt", "section": "9"}).status_code == 400


def test_diff_page_and_api(client):
    page = client.get("/diff", params={"ticker": "TST"})
    assert page.status_code == 200 and "FY2024 → FY2025" in page.text
    assert "<del>$120</del> <ins>$95</ins>" in page.text and 'id="changed"' in page.text
    assert "Choose a company" in client.get("/diff").text
    assert "found it for none" in client.get("/diff", params={"ticker": "NOPE"}).text

    d = client.get("/api/diff", params={"ticker": "TST"}).json()
    assert (d["from"], d["to"], d["unchanged"], d["years_only"]) == (2024, 2025, 2, 1)
    assert [c["kind"] for c in d["changes"]] == ["added", "removed", "changed", "changed"]
    assert client.get("/api/diff", params={"ticker": "TST", "from": 2025, "to": 2024}).status_code == 400


def test_highlighted_marks_and_escapes():
    text = "A <b> debt & covenant"
    assert highlighted(text, [(6, 10)], 0, len(text)) == "A &lt;b&gt; <mark>debt</mark> &amp; covenant"
    assert highlighted(text, [(6, 10)], 4, 10) == "… &gt; <mark>debt</mark> …"
