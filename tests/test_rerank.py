"""The LLM re-ranker, with a fake OpenAI client (no API calls)."""

from types import SimpleNamespace
from typing import Any

import pytest
from openai import OpenAIError

from rag.chunking import Chunk
from rag.config import Settings
from rag.retrieval.base import SearchHit
from rag.retrieval.rerank import Choice, RerankingRetriever, valid_choice


class FakeResponses:
    def __init__(self, best: list[int] | None = None, error: Exception | None = None) -> None:
        self.best, self.error = best, error
        self.inputs: list[str] = []

    def parse(self, **kwargs: Any) -> Any:
        self.inputs.append(kwargs["input"])
        if self.error:
            raise self.error
        parsed = None if self.best is None else Choice(best=self.best)
        return SimpleNamespace(
            output_parsed=parsed, usage=SimpleNamespace(input_tokens=100, output_tokens=5)
        )


class FakeInner:
    name = "fake"

    def __init__(self, n: int) -> None:
        self.chunks = [Chunk(f"d#{i}", "d", "D", "Doc", "S", i, f"text {i}") for i in range(n)]
        self.asked: list[int] = []

    def reset(self) -> None: ...

    def add(self, chunks: Any) -> int:
        return len(chunks)

    def count(self) -> int:
        return len(self.chunks)

    def search(self, question: str, k: int) -> list[SearchHit]:
        self.asked.append(k)
        return [SearchHit(c, 1.0 / (i + 1)) for i, c in enumerate(self.chunks[:k])]


def make(responses: FakeResponses, n: int = 12) -> tuple[RerankingRetriever, FakeInner]:
    inner = FakeInner(n)
    client = SimpleNamespace(responses=responses)
    return RerankingRetriever(inner, client, Settings(_env_file=None)), inner  # type: ignore[arg-type]


def test_valid_choice_drops_out_of_range_repeats_and_extras() -> None:
    assert valid_choice([3, 3, 0, 99, -1, 1, 2], available=5, k=2) == [2, 0]


def test_the_chosen_passages_come_first_in_the_models_order() -> None:
    retriever, inner = make(FakeResponses(best=[9, 2]))
    hits = retriever.search("q", 3)
    assert [h.chunk.id for h in hits] == ["d#8", "d#1", "d#0"]  # then the retriever's own order
    assert inner.asked == [20]  # asked for the candidates, not for k
    assert retriever.calls == 1 and retriever.fallbacks == 0 and retriever.input_tokens == 100


def test_passages_are_numbered_from_one_in_the_prompt() -> None:
    responses = FakeResponses(best=[1])
    make(responses)[0].search("What is X?", 2)
    assert (
        "Question: What is X?" in responses.inputs[0]
        and "[1] Doc | section: S" in responses.inputs[0]
    )


@pytest.mark.parametrize(
    "responses",
    [FakeResponses(error=OpenAIError("boom")), FakeResponses(best=None), FakeResponses(best=[50])],
)
def test_a_failed_or_useless_reply_keeps_the_retrievers_order_and_is_counted(
    responses: FakeResponses,
) -> None:
    retriever, _ = make(responses)
    assert [h.chunk.id for h in retriever.search("q", 3)] == ["d#0", "d#1", "d#2"]
    assert retriever.fallbacks == 1


def test_a_single_result_needs_no_model_call() -> None:
    responses = FakeResponses(best=[1])
    retriever, _ = make(responses, n=1)
    assert len(retriever.search("q", 5)) == 1 and retriever.calls == 0
