"""generate.answer() against a fake OpenAI client: no network, no cost."""

import pytest

from rag.chunking import Chunk
from rag.config import Settings
from rag.generate import REFUSAL, Answer, AnswerError, CitedAnswer, answer
from rag.retrieval import SearchHit
from tests.fakes import FakeResponsesClient


def hits(n: int) -> list[SearchHit]:
    return [SearchHit(Chunk(f"d#{i}", "d", "D", "Doc", "S", i, f"text {i}"), 1.0) for i in range(n)]


def ask(client: FakeResponsesClient, settings: Settings | None = None, n_hits: int = 2) -> Answer:
    s = settings or Settings(_env_file=None)
    return answer(client, s, "When?", hits(n_hits))  # type: ignore[arg-type]


def test_reports_cited_and_invalid_passages_and_token_counts() -> None:
    client = FakeResponsesClient(
        "Filed 15 Jan.", citations=[9, 1, 1], input_tokens=1234, output_tokens=56
    )
    result = ask(client, n_hits=2)
    assert result.text == "Filed 15 Jan."
    assert result.cited == [1, 9]
    assert result.invalid_citations == [9]  # only passages [1] and [2] exist
    assert (result.input_tokens, result.output_tokens) == (1234, 56)


def test_cost_follows_the_configured_prices() -> None:
    settings = Settings(_env_file=None, openai_price_input=0.10, openai_price_output=0.50)
    result = ask(FakeResponsesClient("x", input_tokens=1000, output_tokens=200), settings)
    assert result.cost_usd == pytest.approx(0.0002)  # (1000 * 0.10 + 200 * 0.50) / 1_000_000


def test_cost_is_unknown_without_prices() -> None:
    assert ask(FakeResponsesClient("x")).cost_usd is None


def test_document_content_is_not_stored_by_the_provider() -> None:
    client = FakeResponsesClient("x")
    ask(client)
    assert client.calls[0]["store"] is False  # privacy property: easy to delete by accident


def test_uses_the_configured_model_and_sends_the_passages() -> None:
    client = FakeResponsesClient("x")
    ask(client, Settings(_env_file=None, openai_model="some-model"))
    call = client.calls[0]
    assert call["model"] == "some-model"
    assert "[1] Doc" in call["input"] and call["input"].endswith("Question: When?")


def test_a_response_without_usage_data_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="usage"):
        ask(FakeResponsesClient("x", usage=False))


def test_the_reply_shape_is_requested_from_the_api() -> None:
    client = FakeResponsesClient()
    ask(client)
    assert client.calls[0]["text_format"] is CitedAnswer


def test_an_unanswerable_reply_displays_the_refusal_sentence() -> None:
    result = ask(FakeResponsesClient("", answerable=False))
    assert result.answerable is False and result.display == REFUSAL


def test_a_response_with_nothing_parsed_is_an_error() -> None:
    with pytest.raises(AnswerError, match="no structured reply"):
        ask(FakeResponsesClient(parsed=False))
