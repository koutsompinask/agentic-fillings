from rag.chunking import Chunk
from rag.generate import build_input
from rag.retrieval import SearchHit


def test_build_input_numbers_passages_and_puts_question_last() -> None:
    def hit(title: str, section: str, text: str, n: int) -> SearchHit:
        chunk = Chunk(f"d#{n}", "d", "D", title, section, n, text)
        return SearchHit(chunk=chunk, score=1.0)

    hits = [hit("APPLE", "Risk Factors", "Filed 15 Jan", 0), hit("Exhibit", "", "Note 8", 1)]
    prompt = build_input("When?", hits)
    assert "[1] APPLE | section: Risk Factors" in prompt
    assert "[2] Exhibit | section: -" in prompt
    assert prompt.endswith("Question: When?")
