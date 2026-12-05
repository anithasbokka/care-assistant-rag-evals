import pytest

from careassist.chunking import chunk_markdown, load_corpus

DOC = """# Returns

Intro line.

## Return period

Fourteen days.

## Empty section

## Fees

A fee applies.
"""


def test_sections_become_chunks_with_citable_ids():
    chunks = chunk_markdown("returns", DOC)
    assert [c.source_id for c in chunks] == ["returns#overview", "returns#return-period", "returns#fees"]
    assert chunks[1].text == "Fourteen days."
    assert chunks[1].indexed_text.startswith("Returns. Return period.")


def test_long_section_is_windowed_with_overlap_and_shared_source():
    body = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_markdown("doc", f"# T\n\n## Long\n\n{body}\n", max_words=100, overlap=20)
    assert [c.chunk_id for c in chunks] == ["doc#long-0", "doc#long-1", "doc#long-2"]
    assert {c.source_id for c in chunks} == {"doc#long"}
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert chunks[-1].text.split()[-1] == "w249"


def test_overlap_must_be_smaller_than_window():
    with pytest.raises(ValueError):
        chunk_markdown("doc", DOC, max_words=10, overlap=10)


def test_empty_corpus_directory_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)
