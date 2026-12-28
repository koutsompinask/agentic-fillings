"""One search per company: finding the names, and merging what each search returns."""

from collections.abc import Sequence

import pytest

from rag.chunking import Chunk, Document
from rag.retrieval.base import SearchHit
from rag.retrieval.per_company import PerCompanyRetriever, company_pattern

TITLES = {
    "APPLE": "Apple Inc. - Form 10-K, fiscal year ended 2026-09-26",
    "JPMORGAN": "JPMORGAN CHASE & CO - Form 10-K, fiscal year ended 2025-12-31",
    "COCACOLA": "COCA COLA CO - Form 10-K, fiscal year ended 2025-12-31",
    "EXXONMOBIL": "EXXON MOBIL CORP - Form 10-K, fiscal year ended 2025-12-31",
    "AMAZON": "AMAZON COM INC - Form 10-K, fiscal year ended 2025-12-31",
    "TESLA": "Tesla, Inc. - Form 10-K, fiscal year ended 2025-12-31",
}
DOCUMENTS = [Document(code.lower(), code, title, "") for code, title in TITLES.items()]


@pytest.mark.parametrize(
    ("code", "text"),
    [
        ("JPMORGAN", "How much did JPMorgan Chase earn?"),
        ("JPMORGAN", "jpmorgan's profit"),
        ("COCACOLA", "Which is bigger, Coca-Cola or Tesla?"),
        ("EXXONMOBIL", "Did ExxonMobil drill more than Exxon Mobil did?"),
        ("AMAZON", "Amazon's revenue"),
        ("TESLA", "revenue of Tesla, Inc."),
    ],
)
def test_company_names_are_found_in_their_usual_spellings(code: str, text: str) -> None:
    assert company_pattern(TITLES[code]).search(text)


def test_a_company_is_not_found_inside_another_word() -> None:
    assert not company_pattern(TITLES["APPLE"]).search("We bought pineapple and apples.")


class StubRetriever:
    """Returns chunks whose text shares words with the question, with a record of the queries."""

    name = "stub"

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.queries: list[str] = []

    def reset(self) -> None: ...

    def add(self, chunks: Sequence[Chunk]) -> int:
        return len(chunks)

    def count(self) -> int:
        return len(self.chunks)

    def search(self, question: str, k: int) -> list[SearchHit]:
        self.queries.append(question)
        words = set(question.lower().replace("?", "").split())
        scored = [(len(words & set(c.text.lower().split())), c) for c in self.chunks]
        ranked = sorted(scored, key=lambda sc: -sc[0])
        return [SearchHit(c, float(s)) for s, c in ranked[:k]]


def chunk(n: int, code: str, text: str) -> Chunk:
    return Chunk(f"{code}#{n}", code, code, TITLES[code], "", n, text)


CHUNKS = [
    chunk(0, "APPLE", "employees total 164,000 people apple"),
    chunk(1, "APPLE", "employees employees employees gift"),
    chunk(2, "JPMORGAN", "employees total 318,000 people jpmorgan chase"),
    chunk(3, "JPMORGAN", "employees employees employees tax"),
    chunk(4, "TESLA", "employees total 125,000 people tesla"),
]


def test_each_named_company_gets_a_result_and_they_are_interleaved() -> None:
    inner = StubRetriever(CHUNKS)
    retriever = PerCompanyRetriever(inner, DOCUMENTS)
    hits = retriever.search("Which has more employees, JPMorgan Chase or Apple?", 2)
    codes = [h.chunk.doc_code for h in hits]
    assert codes[:2] == ["JPMORGAN", "APPLE"] or codes[:2] == ["APPLE", "JPMORGAN"]
    assert set(codes) == {"APPLE", "JPMORGAN"} and len(hits) == 4  # k=2 for each company


def test_the_other_companys_name_is_removed_from_each_search() -> None:
    inner = StubRetriever(CHUNKS)
    PerCompanyRetriever(inner, DOCUMENTS).search("Which has more employees, Apple or Tesla?", 3)
    assert len(inner.queries) == 2
    assert any("Apple" in q and "Tesla" not in q for q in inner.queries)
    assert any("Tesla" in q and "Apple" not in q for q in inner.queries)


def test_a_question_naming_one_or_no_company_is_searched_once_unchanged() -> None:
    inner = StubRetriever(CHUNKS)
    retriever = PerCompanyRetriever(inner, DOCUMENTS)
    question = "How many employees does Apple have?"
    retriever.search(question, 3)
    retriever.search("What is the risk of inflation?", 3)
    assert inner.queries == [question, "What is the risk of inflation?"]


def test_each_company_gets_at_most_k_and_one_without_chunks_adds_none() -> None:
    inner = StubRetriever(CHUNKS)
    hits = PerCompanyRetriever(inner, DOCUMENTS).search("Amazon or Apple employees?", 3)
    assert len(hits) <= 3
    assert {h.chunk.doc_code for h in hits} == {"APPLE"}  # no Amazon chunk exists
    both = PerCompanyRetriever(inner, DOCUMENTS).search("Apple or JPMorgan employees?", 1)
    assert len(both) == 2
