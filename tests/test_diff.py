import json

import pytest

from secsearch import cli, parse
from secsearch.diff import diff_texts, diff_years, paragraphs, sentence_edits, word_diff

COMPETITION = "We face intense competition in every market. Competitors may cut prices. This could reduce our margins."
SUPPLY = "We rely on a few suppliers for key components. A disruption could delay our shipments to customers."
CYBER = "Cyberattacks could disrupt our systems. Attackers increasingly use new tools to target companies like ours."
DEBT = "Our debt agreements contain covenants that limit our flexibility. A breach could accelerate repayment."
AI = "Our use of artificial intelligence may expose us to new regulation, litigation and reputational harm."
RATES = "In fiscal 2024 interest rates rose 2 percent and our borrowing costs increased by $120 million."
PLAN = "We expect to finish moving our billing systems to the cloud by the end of fiscal 2024."

OLD = "\n\n".join(["Competition Risks", COMPETITION, SUPPLY, "Operational Risks", CYBER, DEBT, RATES, PLAN])
NEW = "\n\n".join(["Operational Risks", CYBER,                                 # reordered, unchanged
                   "Competition Risks", COMPETITION,
                   SUPPLY.replace("A disruption could delay our shipments to customers.",
                                  "Tariffs on imported components could raise our costs."),
                   AI,                                                         # new
                   RATES.replace("2024", "2025").replace("2 percent", "1 percent").replace("120", "95"),
                   PLAN.replace("2024", "2025")])                             # only the year rolled forward
# DEBT removed


def test_paragraph_changes():
    unchanged, years_only, restructured, changes = diff_texts(OLD, NEW)
    assert (unchanged, years_only, restructured) == (2, 1, 0)
    assert [(c.kind, c.heading) for c in changes] == \
        [("added", "Competition Risks"), ("removed", "Operational Risks"), ("changed", "Competition Risks"),
         ("changed", "Competition Risks")]
    added, removed, changed, amounts = changes
    assert added.new.text == AI and removed.old.text == DEBT
    assert changed.edits == [("A disruption could delay our shipments to customers.", None),
                             (None, "Tariffs on imported components could raise our costs.")]
    assert changed.removed_sentences == ["A disruption could delay our shipments to customers."]
    assert 0.5 <= changed.similarity < amounts.similarity < 1
    assert amounts.edits == [(RATES, RATES.replace("2024", "2025").replace("2 percent", "1 percent")
                              .replace("120", "95"))]                  # amounts are a real change, not hidden


def test_split_paragraph_reports_only_the_new_sentence():
    a = "Hurricanes may damage our coastal refineries badly."
    b = "Floods could halt pipeline deliveries for weeks."
    c = "Insurance premiums keep rising across every region."
    d = "Regulators might impose stricter emission limits soon."
    e = "Wildfires now threaten several western storage terminals."
    old = " ".join([a, b, c, d])
    new = " ".join([a, b]) + "\n\n" + " ".join([c, d, e])
    unchanged, years_only, restructured, changes = diff_texts(old, new)
    assert (unchanged, years_only, restructured) == (0, 0, 1)
    assert [(ch.kind, ch.edits) for ch in changes] == [("changed", [(None, e)])]


def test_sentence_and_word_edits():
    old = "Prices may fall. To compete, we must enlist developers. Demand is cyclical."
    new = "Prices may fall. To compete successfully, we must enlist developers. Supply is tight. Demand is cyclical."
    edits = sentence_edits(old, new)
    assert edits == [("To compete, we must enlist developers.", "To compete successfully, we must enlist developers."),
                     (None, "Supply is tight.")]
    assert sentence_edits("A b. Old c.", "A b. New c.") == [("Old c.", "New c.")]          # one-for-one: a pair
    assert word_diff("To compete, we must enlist developers.", "To compete successfully, we must enlist developers.") \
        == [("=", "To"), ("-", "compete,"), ("+", "compete successfully,"), ("=", "we must enlist developers.")]


def test_identical_texts_have_no_changes():
    assert diff_texts(OLD, OLD) == (6, 0, 0, [])
    assert diff_texts(OLD, OLD.upper().replace(".", "")) == (6, 0, 0, [])  # case and punctuation ignored


def test_cli_shows_a_rewording_inline(tmp_path, capsys):
    old = COMPETITION + " " + "To compete, we must enlist developers to write applications for our platform."
    new = COMPETITION + " " + "To compete successfully, we must enlist developers to write applications for our platform."
    write_sections(tmp_path, 2024, old)
    write_sections(tmp_path, 2025, new)
    assert cli.main(["diff", "TST", "--data-dir", str(tmp_path)]) == 0
    assert "  ~ To [-compete,-] {+compete successfully,+} we must enlist developers" in capsys.readouterr().out


def test_page_break_continuation_is_joined_and_bullets_are_not_headings():
    ps = paragraphs("Risk Heading\n\nWe may be unable to obtain\n\ncomponents on time.\n\n•supplier delays")
    assert [(p.text, p.heading) for p in ps] == [("We may be unable to obtain components on time.", "Risk Heading"),
                                                ("•supplier delays", "Risk Heading")]


def write_sections(data_dir, year, text, by_reference=False, ticker="TST"):
    folder = data_dir / "sections" / ticker
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"ticker": ticker, "company": "Test Co", "fiscal_year": year, "filing_date": f"{year + 1}-02-01",
            "document_url": f"https://example.test/{year}.htm"}
    record = {"parser_version": parse.PARSER_VERSION, "meta": meta,
              "sections": {"1A": {"text": text, "by_reference": by_reference}}}
    (folder / f"acc-{year}.json").write_text(json.dumps(record))


@pytest.fixture
def data_dir(tmp_path):
    write_sections(tmp_path, 2023, OLD.replace(COMPETITION, COMPETITION + " Prices fell."))
    write_sections(tmp_path, 2024, OLD)
    write_sections(tmp_path, 2025, NEW)
    return tmp_path


def test_diff_years_defaults_to_the_latest_two(data_dir):
    d = diff_years(data_dir, "tst")
    assert (d.old_meta["fiscal_year"], d.new_meta["fiscal_year"]) == (2024, 2025)
    assert len(d.of("added")) == 1 and d.ticker == "TST"
    assert diff_years(data_dir, "TST", new_year=2024).old_meta["fiscal_year"] == 2023
    with pytest.raises(ValueError, match="available: 2023, 2024, 2025"):
        diff_years(data_dir, "TST", 2019, 2025)


def test_diff_needs_two_real_sections(tmp_path):
    write_sections(tmp_path, 2024, OLD)
    write_sections(tmp_path, 2025, "See Risk Factors in the Annual Report.", by_reference=True)
    with pytest.raises(ValueError, match="found it for 2024"):
        diff_years(tmp_path, "TST")


def test_cli_diff(data_dir, capsys):
    assert cli.main(["diff", "TST", "--data-dir", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("TST | Test Co | Item 1A Risk Factors: FY2024 (filed 2025-02-01) -> FY2025")
    assert "1 new, 1 removed, 2 changed paragraphs; 2 unchanged, 0 only split, merged or moved, " \
        "1 with only the year rolled forward" in out
    assert "[-$120-] {+$95+}" in out
    assert f"+ {AI}" in out and f"- {DEBT}" in out
    assert "  - A disruption could delay our shipments to customers.\n" \
        "  + Tariffs on imported components could raise our costs." in out and "\033[" not in out

    assert cli.main(["diff", "TST", "--summary", "--from", "2023", "--to", "2024", "--data-dir", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert "0 new, 0 removed, 1 changed paragraphs" in out and "===" not in out

    assert cli.main(["diff", "NOPE", "--data-dir", str(data_dir)]) == 2
    assert "found it for none" in capsys.readouterr().err
    assert cli.main(["diff", "TST", "--to", "2023", "--data-dir", str(data_dir)]) == 2
    assert "no fiscal year before 2023" in capsys.readouterr().err
    assert cli.main(["diff", "TST", "--from", "2025", "--to", "2024", "--data-dir", str(data_dir)]) == 2
    assert "must come before" in capsys.readouterr().err
