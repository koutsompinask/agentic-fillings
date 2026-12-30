"""What happens when the model, the network or the budget fails, and the one tool round.

Nothing here calls the network: `ScriptedClient` plays the model, including its failures.
"""

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml
from openai import APITimeoutError, OpenAI, RateLimitError
from pydantic import ValidationError

from evals import runner
from rag import generate
from rag.budget import Budget, BudgetExceeded
from rag.chunking import Chunk
from rag.config import Settings
from rag.generate import AnswerError, CitedAnswer
from rag.retrieval import SearchHit
from tests.fakes import FakeFunctionCall, FakeRetriever, ScriptedClient, reply
from tests.test_run_metadata import index_fully, make_dataset

REQUEST = httpx2.Request("POST", "https://api.example/v1/responses")


def settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def hits() -> list[SearchHit]:
    chunk = Chunk("d#0", "d", "D", "Doc", "S", 0, "Net sales were 383,285 million.")
    return [SearchHit(chunk, 1.0)]


def ask(client: ScriptedClient, config: Settings, budget: Budget | None = None) -> generate.Answer:
    return generate.answer(client, config, "How much?", hits(), budget)  # type: ignore[arg-type]


def calc(expression: str, call_id: str = "call_1") -> FakeFunctionCall:
    return FakeFunctionCall(json.dumps({"expression": expression}), call_id=call_id)


# --- the single tool round -------------------------------------------------------------


def test_tools_are_not_offered_unless_the_calculator_is_on() -> None:
    client = ScriptedClient(reply("42", citations=[1]))
    ask(client, settings())
    assert "tools" not in client.calls[0]


def test_the_model_can_ask_for_one_calculation_and_then_answers() -> None:
    client = ScriptedClient(
        reply(tool_calls=[calc("383285 - 394328")], input_tokens=100, output_tokens=10),
        reply("-11,043 million", citations=[1], input_tokens=150, output_tokens=20),
    )
    result = ask(client, settings(calculator=True))

    assert result.text == "-11,043 million"
    assert [(t.expression, t.result) for t in result.tool_calls] == [("383285 - 394328", "-11043")]
    assert (result.input_tokens, result.output_tokens) == (250, 30)  # both calls are counted
    first, second = client.calls
    assert first["tools"][0]["name"] == "calculate"
    assert "tools" not in second  # the follow-up cannot ask for another round
    sent = second["input"]
    assert sent[0]["role"] == "user" and "Question: How much?" in sent[0]["content"]
    assert set(sent[1]) == {"type", "call_id", "name", "arguments"}  # no SDK-only fields
    assert sent[2] == {"type": "function_call_output", "call_id": "call_1", "output": "-11043"}


def test_a_model_that_asks_again_after_the_round_gets_no_second_round() -> None:
    client = ScriptedClient(
        reply(tool_calls=[calc("1 + 1")]),
        reply(tool_calls=[calc("2 + 2")]),  # ignored: this call was made without tools
    )
    with pytest.raises(AnswerError, match="no structured reply"):
        ask(client, settings(calculator=True))
    assert len(client.calls) == 2  # never a third: there is no loop


def test_an_expression_that_is_not_arithmetic_is_refused_and_reported_to_the_model() -> None:
    client = ScriptedClient(
        reply(tool_calls=[calc("__import__('os').system('id')")]),
        reply("cannot compute", answerable=False),
    )
    result = ask(client, settings(calculator=True))
    output = client.calls[1]["input"][-1]["output"]
    assert output.startswith("error:")
    assert result.tool_calls[0].result == output


def test_only_a_few_calculations_per_round_are_run() -> None:
    many = [calc(f"{i} + 1", call_id=f"c{i}") for i in range(generate.MAX_TOOL_CALLS + 3)]
    client = ScriptedClient(reply(tool_calls=many), reply("done", citations=[1]))
    result = ask(client, settings(calculator=True))
    assert len(result.tool_calls) == generate.MAX_TOOL_CALLS


def test_a_tool_call_is_ignored_when_the_calculator_is_off() -> None:
    client = ScriptedClient(reply(tool_calls=[calc("1 + 1")]))
    with pytest.raises(AnswerError):
        ask(client, settings())
    assert len(client.calls) == 1


# --- failures of the model call ---------------------------------------------------------


def failing_answer() -> ValidationError:
    try:
        CitedAnswer.model_validate({"answerable": "maybe"})
    except ValidationError as error:
        return error
    raise AssertionError("expected a validation error")


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(APITimeoutError(request=REQUEST), id="timeout"),
        pytest.param(
            RateLimitError("slow down", response=httpx2.Response(429, request=REQUEST), body=None),
            id="rate-limit",
        ),
    ],
)
def test_transport_failures_become_an_error_row_and_the_run_goes_on(error: Exception) -> None:
    client = ScriptedClient(error)
    item = {"id": "s1", "type": "lookup", "question": "How much?"}
    row = runner.answer_row(client, settings(), item, hits())  # type: ignore[arg-type]
    assert row["error"].startswith(type(error).__name__)
    assert len(client.calls) == 1  # no retry loop of our own on top of the client's


def test_a_malformed_reply_is_an_answer_error() -> None:
    client = ScriptedClient(failing_answer())
    with pytest.raises(AnswerError, match="did not match the schema"):
        ask(client, settings())


def test_a_reply_without_usage_data_is_refused() -> None:
    bad = reply("x")
    bad.usage = None
    with pytest.raises(AnswerError, match="usage"):
        ask(ScriptedClient(bad), settings())


def test_the_client_has_a_timeout_and_a_bounded_number_of_retries() -> None:
    from rag.openai_client import make_client

    client = make_client(settings(openai_api_key="sk-test"))
    assert isinstance(client, OpenAI)
    assert client.timeout == 60.0
    assert client.max_retries == 2


# --- the cost ceiling -------------------------------------------------------------------

PRICES = {"openai_price_input": 1000.0, "openai_price_output": 1000.0}  # $0.001 per token


def test_no_call_is_made_once_the_ceiling_is_reached() -> None:
    config = settings(max_run_cost_usd=0.01, **PRICES)
    budget = Budget.from_settings(config)
    budget.charge(10, 0)  # $0.01
    client = ScriptedClient()  # any call would fail the test
    with pytest.raises(BudgetExceeded):
        ask(client, config, budget)
    assert client.calls == []


def test_each_call_of_a_tool_round_is_charged() -> None:
    config = settings(calculator=True, max_run_cost_usd=100, **PRICES)
    budget = Budget.from_settings(config)
    client = ScriptedClient(
        reply(tool_calls=[calc("1 + 1")], input_tokens=10, output_tokens=0),
        reply("2", citations=[1], input_tokens=20, output_tokens=0),
    )
    ask(client, config, budget)
    assert budget.calls == 2
    assert budget.spent_usd == pytest.approx(0.03)


def test_the_ceiling_can_stop_a_tool_round_between_its_two_calls() -> None:
    config = settings(calculator=True, max_run_cost_usd=0.01, **PRICES)
    budget = Budget.from_settings(config)
    client = ScriptedClient(reply(tool_calls=[calc("1 + 1")], input_tokens=10, output_tokens=0))
    with pytest.raises(BudgetExceeded):
        ask(client, config, budget)
    assert len(client.calls) == 1


def test_a_run_stops_cleanly_at_the_ceiling_and_keeps_what_it_has(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = make_dataset(tmp_path / "data")
    qa = yaml.safe_load((root / "qa.yaml").read_text())
    qa += [dict(qa[0], id="s002"), dict(qa[0], id="s003")]
    (root / "qa.yaml").write_text(yaml.safe_dump(qa))
    monkeypatch.setenv("DATASET_DIR", str(root))
    config = settings(max_run_cost_usd=0.01, **PRICES)
    fake = FakeRetriever()
    index_fully(fake, config)
    client = ScriptedClient(reply("w5", citations=[1], input_tokens=10, output_tokens=0))
    monkeypatch.setattr(runner, "build_retriever", lambda s, b=None: fake)
    monkeypatch.setattr(runner, "make_client", lambda s: client)
    monkeypatch.setattr(runner, "PROJECT_DIR", tmp_path)

    path = runner.run(config, with_answers=True)

    meta, *rows = (json.loads(line) for line in path.read_text().splitlines())
    assert [r["id"] for r in rows] == ["s001"]  # the first answer used the whole ceiling
    assert "ceiling" in meta["metadata"]["stopped_early"]
    assert "1 of 3 questions done" in meta["metadata"]["stopped_early"]
    assert len(client.calls) == 1


def test_the_reranker_stops_the_run_at_the_ceiling_instead_of_falling_back() -> None:
    from rag.retrieval.rerank import RerankingRetriever

    config = settings(max_run_cost_usd=0.01, **PRICES)
    budget = Budget.from_settings(config)
    budget.charge(10, 0)
    inner = FakeRetriever()
    inner.add([Chunk(f"d#{i}", "d", "D", "Doc", "S", i, f"word{i}") for i in range(3)])
    ranker = RerankingRetriever(inner, ScriptedClient(), config, budget)  # type: ignore[arg-type]
    with pytest.raises(BudgetExceeded):
        ranker.search("word0 word1", 2)


def test_a_question_over_the_length_limit_is_refused_before_any_paid_call() -> None:
    client = ScriptedClient()  # any call would fail the test
    with pytest.raises(AnswerError, match="MAX_QUESTION_CHARS"):
        generate.answer(client, settings(max_question_chars=50), "x" * 51, hits())  # type: ignore[arg-type]
    assert client.calls == []
