"""What gets embedded for a chunk: its own words, or the document and section first."""

from rag.chunking import Chunk
from rag.retrieval.vector import embedding_text

CHUNK = Chunk(
    "exxon#9", "exxon", "EXXON", "EXXON MOBIL CORP - Form 10-K", "Leases", 9, "Total | 1 | 2"
)


def test_plain_text_is_the_chunk_text_unchanged() -> None:
    assert embedding_text(CHUNK, with_context=False) == "Total | 1 | 2"


def test_context_puts_the_document_and_section_in_front() -> None:
    assert embedding_text(CHUNK, with_context=True) == (
        "EXXON MOBIL CORP - Form 10-K | Leases\nTotal | 1 | 2"
    )


def test_a_chunk_without_a_section_gets_only_the_document_title() -> None:
    bare = Chunk("a#0", "a", "A", "Doc A", "", 0, "words")
    assert embedding_text(bare, with_context=True) == "Doc A\nwords"
