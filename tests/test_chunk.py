import json

import pytest

from secsearch import chunk, parse
from secsearch.chunk import build_chunks, chunk_record, chunk_spans, load_chunks, text_hash


def sentence(i: int, words: int = 20) -> str:
    """A sentence of exactly `words` words."""
    return f"Sentence {i} " + " ".join(["word"] * (words - 3)) + " end."


def paragraph(i: int, sentences: int = 5) -> str:   # 100 words
    return " ".join(sentence(i * 100 + k) for k in range(sentences))


def words(text: str) -> int:
    return len(text.split())


def check(text: str, spans: list[tuple[int, int]]) -> list[str]:
    """Chunks are ordered, non-overlapping slices covering every word of the text."""
    pieces = [text[s:e] for s, e in spans]
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert sum(map(words, pieces)) == words(text)
    return pieces


def test_paragraphs_packed_between_min_and_max():
    text = "\n\n".join(paragraph(i) for i in range(10))          # 1,000 words
    pieces = check(text, chunk_spans(text))
    assert [words(p) for p in pieces] == [400, 400, 200]
    assert pieces[0].startswith("Sentence 0 ") and pieces[1].startswith("Sentence 400 ")


def test_long_paragraph_split_at_sentences_not_abbreviations():
    body = " ".join(sentence(i) for i in range(30))               # one 600-word paragraph
    text = "The U.S. Treasury and Acme Inc. disagree. " + body
    pieces = check(text, chunk_spans(text))
    assert len(pieces) == 2 and all(words(p) <= chunk.MAX_WORDS for p in pieces)
    assert pieces[0].startswith("The U.S. Treasury and Acme Inc. disagree.")
    assert all(p.endswith("end.") for p in pieces)                # cut at sentence ends


def test_run_on_sentence_split_into_word_windows():
    text = " ".join(["word"] * 900) + "."
    pieces = check(text, chunk_spans(text))
    assert [words(p) for p in pieces] == [400, 500]             # 100-word tail merged under the 500 cap


def test_heading_moves_with_its_text():
    text = "\n\n".join([paragraph(0), paragraph(1), paragraph(2), "Liquidity and Capital Resources",
                        paragraph(3), paragraph(4), paragraph(5)])
    pieces = check(text, chunk_spans(text))
    assert pieces[1].startswith("Liquidity and Capital Resources\n\nSentence 300")
    assert not pieces[0].rstrip().endswith("Resources")


def test_short_section_is_one_chunk_and_tail_merges_within_cap():
    assert chunk_spans("Short section.") == [(0, 14)]
    assert chunk_spans("") == []
    text = "\n\n".join([paragraph(0), paragraph(1), paragraph(2), paragraph(3), "A short tail sentence here."])
    pieces = check(text, chunk_spans(text))
    assert [words(p) for p in pieces] == [405]                     # 400 + tail of 5 merged (cap 500)


def test_hard_cap_respected_for_small_chunk():
    # 150-word chunk followed by a 380-word unit: 530 > hard cap, so the small chunk stays alone
    text = paragraph(0) + " " + " ".join(sentence(9, 25) for _ in range(2)) + "\n\n" + \
        " ".join(sentence(i, 20) for i in range(19))
    pieces = check(text, chunk_spans(text))
    assert [words(p) for p in pieces] == [150, 380]


def test_text_hash_ignores_case_and_punctuation():
    assert text_hash("Our  results, may vary.") == text_hash("our results may vary")
    assert text_hash("our results may vary") != text_hash("our results may not vary")


@pytest.fixture
def record():
    text_1a = "\n\n".join(paragraph(i) for i in range(6))
    return {
        "meta": {"ticker": "TST", "company": "Test Co", "sector": None, "fiscal_year": 2024,
                 "filing_date": "2025-02-20", "period_of_report": "2024-12-31", "form": "10-K",
                 "accession": "0001234567-25-000010", "document_url": "https://example.test/doc.htm",
                 "filing_index_url": "https://example.test/index.htm"},
        "sections": {
            "1A": {"text": text_1a, "by_reference": False},
            "1": {"text": "We make widgets.", "by_reference": False},
            "7A": {"text": "See Market Risk in Item 7.", "by_reference": True},
        },
    }


def test_chunk_record_metadata_and_slices(record):
    chunks = chunk_record(record)
    assert [(c["item"], c["position"]) for c in chunks] == [("1", 0), ("1A", 0), ("1A", 1)]
    c = chunks[1]
    assert c["id"] == "0001234567-25-000010:1A:0"
    assert (c["ticker"], c["sector"], c["fiscal_year"], c["item_title"]) == ("TST", None, 2024, "Risk Factors")
    assert c["document_url"] == "https://example.test/doc.htm" and c["words"] == 400
    for c in chunks:
        assert record["sections"][c["item"]]["text"][c["char_start"]:c["char_end"]] == c["text"]
    assert all(c["item"] != "7A" for c in chunks)                  # pointer-only section skipped


def test_build_chunks_writes_sorted_jsonl(tmp_path, record):
    later = json.loads(json.dumps(record))
    later["meta"].update(fiscal_year=2025, accession="0001234567-26-000010")
    other = json.loads(json.dumps(record))
    other["meta"].update(ticker="AAA", accession="0000000001-25-000001")
    for r in (later, record, other):
        r["parser_version"] = parse.PARSER_VERSION
        path = tmp_path / "sections" / r["meta"]["ticker"] / f"{r['meta']['accession']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(r))

    stats = build_chunks(tmp_path)
    first = (tmp_path / "chunks.jsonl").read_bytes()
    build_chunks(tmp_path)
    assert (tmp_path / "chunks.jsonl").read_bytes() == first          # reproducible order
    chunks = load_chunks(tmp_path)
    assert [(c["ticker"], c["fiscal_year"]) for c in chunks][::3] == [("AAA", 2024), ("TST", 2024), ("TST", 2025)]
    assert stats["chunks"] == 9 and stats["filings"] == 3
    assert stats["distinct_texts"] == 3                            # same passages in every filing
    assert json.loads((tmp_path / "chunks.meta.json").read_text())["chunker_version"] == chunk.CHUNKER_VERSION


def test_build_chunks_refuses_stale_sections(tmp_path, record):
    record["parser_version"] = parse.PARSER_VERSION - 1
    path = tmp_path / "sections" / "TST" / "x.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="secsearch parse"):
        build_chunks(tmp_path)
