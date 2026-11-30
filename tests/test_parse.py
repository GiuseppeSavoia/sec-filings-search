import json

import pytest

from secsearch import parse
from secsearch.parse import Line, heading_item, html_to_lines, parse_filing, split_sections, title_kind
from tests.conftest import FIXTURES


@pytest.fixture(scope="module")
def standard():
    return parse_filing((FIXTURES / "tenk_standard.htm").read_bytes())


@pytest.fixture(scope="module")
def annual():
    return parse_filing((FIXTURES / "tenk_annual_report.htm").read_bytes())


# --- HTML to lines -------------------------------------------------------------------------------------------

def test_html_to_lines_cleans_markup():
    lines = html_to_lines(b"""<html><head><title>t</title><style>p{}</style></head><body>
        <div style="display: none">hidden <ix:nonNumeric>2024</ix:nonNumeric></div>
        <p>Widgets&#160;&amp; gadgets&#8217; <span>sales</span> grew.</p>
        <p>12</p><p>Table of Contents</p><p>PART II</p><p>____</p><p>ACME | 2024 Form 10-K | 12</p>
        <p>24 2025 FORM 10-K</p>
        <table><tr><td>Net sales</td><td>1,234</td></tr></table>
        </body></html>""")
    assert lines == [Line("Widgets & gadgets’ sales grew."), Line("Net sales 1,234", table=True)]


def test_bullet_list_laid_out_as_table_is_prose():
    lines = html_to_lines("<table><tr><td>&#8226;</td><td>Supply chain disruptions could delay our "
                          "deliveries.</td></tr><tr><td>&#8212;</td><td>1,234</td></tr></table>")
    assert lines == [Line("Supply chain disruptions could delay our deliveries."), Line("— 1,234", table=True)]


# --- headings ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, item", [
    ("ITEM 1A. RISK FACTORS", "1A"),
    ("Item 1A.", "1A"),
    ("Item 1A: Risk Factors", "1A"),
    ("Item 1A — Risk Factors", "1A"),
    ("Item1A.Risk Factors", "1A"),
    ("ITEM 1A", "1A"),
    ("Item 1A .", "1A"),
    ("Items 1 and 2. Business and Properties", "1"),
    ("Item 7. Management’s Discussion and Analysis", "7"),
    ("ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK", "7A"),
    ("Item 1A. Risk Factors 24-31", "1A"),          # table-of-contents row
])
def test_item_heading_variants(text, item):
    assert heading_item(text) == item


@pytest.mark.parametrize("text", [
    "Item 1A of this Form 10-K describes the risks we face.",
    "Item 7 in Part II discusses our results.",
    "Items in transit are recorded at cost.",
    "See Item 1A. Risk Factors.",
    "Item 1A. " + "x" * 300,                          # too long to be a heading
])
def test_cross_references_are_not_headings(text):
    assert heading_item(text) is None


@pytest.mark.parametrize("text, kind", [
    ("Management’s Discussion and Analysis of Financial Condition and Results of Operations", ("7", "")),
    ("MANAGEMENT'S DISCUSSION AND ANALYSIS (continued)", ("7", "")),
    ("Risk Factors 24", ("1A", "")),
    ("RISK FACTORS. " + "The following discussion is long. " * 10,
     ("1A", "The following discussion is long. " * 9 + "The following discussion is long.")),
    ("Business", ("1", "")),
    ("Business Segments", None),                      # Item 1 needs an exact title
    ("REPORT OF INDEPENDENT REGISTERED PUBLIC ACCOUNTING FIRM", (parse.OTHER, "")),
    ("risk factors are described below", None),        # lower case: running text
])
def test_title_kind(text, kind):
    assert title_kind(text) == kind


# --- sections: standard layout -------------------------------------------------------------------------------

def test_table_of_contents_is_skipped(standard):
    assert standard.missing == []
    assert standard.sections["1"].heading == "ITEM 1. BUSINESS"
    assert standard.sections["1"].text.startswith("Test Co designs widgets & gadgets")


def test_cross_reference_sentence_stays_in_text(standard):
    assert "Item 1A of this report describes the risks" in standard.sections["1"].text


def test_risk_factors_split_heading_and_running_header(standard):
    s = standard.sections["1A"]
    assert s.method == "item" and s.heading == "Item 1A."
    paras = s.text.split("\n\n")
    assert paras[0] == "The following risks could materially harm us."      # repeated title dropped
    assert "Supply chain disruptions could delay deliveries of our widgets to customers." in paras
    assert "Cybersecurity incidents could compromise our systems and the data of our customers." in paras
    assert "Risks continue on the next page after a running page header." in paras  # continues after "Item 1A"
    assert not any(p in {"•", "PART I", "Item 1A", "_______________"} for p in paras)
    assert "Unresolved" not in s.text and "None." not in paras


def test_tables_are_dropped_from_sections(standard):
    s = standard.sections["7"]
    assert s.text.startswith("Revenue grew because of strong widget demand.")
    assert "1,234" not in s.text and "Net sales" not in s.text


def test_incorporated_by_reference_is_flagged(standard):
    s = standard.sections["7A"]
    assert s.by_reference and s.method == "item"
    assert "Exhibit 13" in s.text
    assert not standard.sections["7"].by_reference


# --- sections: annual-report layout --------------------------------------------------------------------------

def test_annual_report_layout_found_by_title(annual):
    assert annual.missing == ["1", "7A"]           # no "Business" title; 7A only in the index
    mdna = annual.sections["7"]
    assert mdna.method == "title"
    assert mdna.text.startswith("OVERVIEW")
    # the "FORWARD-LOOKING STATEMENTS" sub-heading does not end the MD&A: its running header comes back
    assert "LIQUIDITY AND CAPITAL RESOURCES" in mdna.text and "access to credit markets" in mdna.text
    assert "RISK FACTORS" not in mdna.text


def test_run_in_heading_and_boundary(annual):
    s = annual.sections["1A"]
    assert s.method == "title" and s.heading.startswith("RISK FACTORS. The following")
    assert s.text.startswith("The following discussion of the material factors")
    assert "geopolitical conflicts" in s.text
    assert "Note 24" not in s.text and "We have audited" not in s.text   # ends at the next title


def test_pointer_item_falls_back_to_title():
    pointer = [Line("Item 7. Management's Discussion and Analysis"),
               Line("See Management's Discussion and Analysis in the Financial Section."),
               Line("Item 8. Financial Statements")]
    body = [Line("MANAGEMENT'S DISCUSSION AND ANALYSIS")] + [Line("Revenue rose on higher volumes. " * 20)] * 3
    tail = [Line("Report of Independent Registered Public Accounting Firm"), Line("We audited.")]
    s = split_sections(pointer + body + tail, ("7",)).sections["7"]
    assert s.method == "title" and not s.by_reference
    assert s.text.count("Revenue rose") == 60 and "We audited" not in s.text


def test_short_pointer_without_title_is_kept_flagged():
    lines = [Line("Item 7A. Market Risk"), Line("See Market Risk Management in the MD&A on page 75."),
             Line("Item 8. Financial Statements")]
    s = split_sections(lines, ("7A",)).sections["7A"]
    assert s.by_reference and s.words == 10

    lines[1] = Line("Quantitative and qualitative disclosures about market risk are set forth under Market Risk.")
    assert split_sections(lines, ("7A",)).sections["7A"].by_reference


def test_title_inside_another_section_keeps_the_pointer():
    lines = [Line("Item 7. Management's Discussion and Analysis")]
    lines += [Line("Sales grew in every region this year. " * 20)] * 3
    lines += [Line("Quantitative and Qualitative Disclosures About Market Risk")]       # MD&A sub-heading
    lines += [Line("Interest rate swaps hedge our floating debt. " * 20)] * 3
    lines += [Line("Item 7A. Quantitative and Qualitative Disclosures About Market Risk"),
              Line("See Quantitative and Qualitative Disclosures About Market Risk in Item 7."),
              Line("Item 8. Financial Statements")]
    parsed = split_sections(lines, ("7", "7A"))
    assert "Interest rate swaps" in parsed.sections["7"].text
    s = parsed.sections["7A"]
    assert s.method == "item" and s.by_reference and "Interest rate swaps" not in s.text
    assert parsed.sections["7"].end_line <= s.start_line


# --- corpus --------------------------------------------------------------------------------------------------

def test_parse_one_writes_and_caches(tmp_path):
    folder = tmp_path / "raw" / "TST"
    folder.mkdir(parents=True)
    (folder / "0001-24-000001.htm").write_bytes((FIXTURES / "tenk_standard.htm").read_bytes())
    meta = {"ticker": "TST", "accession": "0001-24-000001", "document_file": "0001-24-000001.htm",
            "fiscal_year": 2024}
    (folder / "0001-24-000001.json").write_text(json.dumps(meta))
    (tmp_path / "raw" / "submissions").mkdir()
    (tmp_path / "raw" / "submissions" / "CIK0000000001.json").write_text("{}")

    records = parse.parse_corpus(tmp_path, workers=1)
    assert len(records) == 1
    out = tmp_path / "sections" / "TST" / "0001-24-000001.json"
    saved = json.loads(out.read_text())
    assert saved["meta"] == meta and saved["parser_version"] == parse.PARSER_VERSION
    assert set(saved["sections"]) == {"1", "1A", "7", "7A"} and saved["sections"]["7A"]["by_reference"]

    (folder / "0001-24-000001.htm").write_bytes(b"<html>changed</html>")   # cached: not re-read
    assert parse.parse_corpus(tmp_path, workers=1)[0]["sections"] == saved["sections"]
    assert parse.parse_corpus(tmp_path, workers=1, force=True)[0]["sections"] == {}

    (folder / "0001-24-000001.htm").write_bytes((FIXTURES / "tenk_standard.htm").read_bytes())
    meta["fiscal_year"] = 2025                                           # metadata changed: rebuilt
    (folder / "0001-24-000001.json").write_text(json.dumps(meta))
    rebuilt = parse.parse_corpus(tmp_path, workers=1)[0]
    assert rebuilt["meta"]["fiscal_year"] == 2025 and set(rebuilt["sections"]) == {"1", "1A", "7", "7A"}

    cov = parse.coverage(records)
    assert cov["7A"] == {"item": 0, "title": 0, "by_reference": 1, "missing": 0}
    assert cov["1A"]["item"] == 1


def test_parse_corpus_survives_a_broken_document(tmp_path):
    folder = tmp_path / "raw" / "BAD"
    folder.mkdir(parents=True)
    (folder / "x.json").write_text(json.dumps({"ticker": "BAD", "accession": "x", "document_file": "nope.htm"}))
    errors = []
    assert parse.parse_corpus(tmp_path, workers=1, progress=lambda i, n, r, e: errors.append(e)) == []
    assert errors and "FileNotFoundError" in errors[0]
