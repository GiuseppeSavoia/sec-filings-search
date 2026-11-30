import pytest

from secsearch.terms import stem, token_spans, tokenize


@pytest.mark.parametrize("word, expected", [
    ("losses", "loss"), ("loss", "loss"),
    ("taxes", "tax"), ("breaches", "breach"), ("crashes", "crash"),
    ("liabilities", "liability"), ("companies", "company"),
    ("businesses", "business"), ("processes", "process"),
    ("tariffs", "tariff"), ("covenants", "covenant"), ("rates", "rate"),
    ("analysis", "analysis"), ("status", "status"), ("gas", "gas"), ("ais", "ais"),
    ("operating", "operating"),                       # no suffix stripping beyond plurals
])
def test_light_plural_stemmer(word, expected):
    assert stem(word) == expected


def test_tokenize_drops_stopwords_single_letters_and_possessives():
    assert tokenize("The Company's debt covenants, under the U.S. 10-K, are tested in 2025.") == \
        ["company", "debt", "covenant", "10", "tested", "2025"]
    assert tokenize("Don’t rely on AI.") == ["dont", "rely", "ai"]
    assert tokenize("of the and") == []


def test_token_spans_point_into_the_original_text():
    text = "İstanbul: Debt Covenants—breaches"          # "İ".lower() is two characters long
    spans = list(token_spans(text))
    assert [(text[s:e], term) for s, e, term in spans] == \
        [("stanbul", "stanbul"), ("Debt", "debt"), ("Covenants", "covenant"), ("breaches", "breach")]
