from rag.chunking import Chunk
from rag.generate import build_input, parse_citations
from rag.retrieval import SearchHit


def test_parse_citations_flags_nonexistent_passages() -> None:
    cited, invalid = parse_citations("Deadline is 15 Jan [1][3]. Insurance [7].", n_passages=5)
    assert cited == [1, 3, 7]
    assert invalid == [7]


def test_build_input_numbers_passages_and_puts_question_last() -> None:
    def hit(title: str, section: str, text: str, n: int) -> SearchHit:
        chunk = Chunk(f"d#{n}", "d", "D", title, section, n, text)
        return SearchHit(chunk=chunk, score=1.0)

    hits = [hit("APPLE", "Risk Factors", "Filed 15 Jan", 0), hit("Exhibit", "", "Note 8", 1)]
    prompt = build_input("When?", hits)
    assert "[1] APPLE | section: Risk Factors" in prompt
    assert "[2] Exhibit | section: -" in prompt
    assert prompt.endswith("Question: When?")
