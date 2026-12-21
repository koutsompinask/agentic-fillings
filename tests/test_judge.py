"""The judge against a fake OpenAI client: no network, no cost."""

from typing import Any

import pytest

from evals.judge import JudgeError, Judgement, Verdict, judge
from rag.chunking import Chunk
from rag.config import Settings
from rag.prompts import load_prompt
from tests.fakes import FakeResponsesClient

VERDICT = Verdict(grounded_reasoning="g", grounded=False, correct_reasoning="c", correct=True)
CHUNKS = {"d#0": Chunk("d#0", "d", "D", "Doc Inc.", "Revenue", 0, "Sales were 5.")}
ROW: dict[str, Any] = {
    "id": "s001",
    "question": "What were sales?",
    "expected_answer": "5",
    "model_answerable": True,
    "model_answer": "Sales were 5.",
    "cited_chunks": ["d#0"],
    "correct": "LABEL-CORRECT",
    "grounded": "LABEL-GROUNDED",
    "note": "LABEL-NOTE",
}


def run(client: FakeResponsesClient, settings: Settings | None = None, **row: Any) -> Judgement:
    s = settings or Settings(_env_file=None)
    return judge(client, s, ROW | row, CHUNKS)  # type: ignore[arg-type]


def test_returns_both_verdicts_and_token_counts() -> None:
    result = run(FakeResponsesClient(reply=VERDICT, input_tokens=300, output_tokens=40))
    assert (result.verdict.correct, result.verdict.grounded) == (True, False)
    assert (result.input_tokens, result.output_tokens) == (300, 40)


def test_sends_the_prompt_the_row_and_the_passage_but_never_the_labels() -> None:
    client = FakeResponsesClient(reply=VERDICT)
    run(client)
    call = client.calls[0]
    assert call["instructions"] == load_prompt("judge", "v1").text
    assert call["input"] == (
        "Question: What were sales?\n\n"
        "Expected answer: 5\n\n"
        "Model answer: Sales were 5.\n\n"
        "Cited passages:\n\n[1] Doc Inc. | section: Revenue\nSales were 5."
    )
    assert call["text_format"] is Verdict
    assert call["store"] is False


def test_an_answer_without_citations_is_judged_with_no_passages() -> None:
    client = FakeResponsesClient(reply=VERDICT)
    run(client, cited_chunks=[])
    assert client.calls[0]["input"].endswith("Cited passages:\n\n(none)")


def test_the_judge_model_is_its_own_setting_and_its_cost_is_not_guessed() -> None:
    same = Settings(_env_file=None, openai_price_input=0.1, openai_price_output=0.5)
    other = same.model_copy(update={"judge_model": "bigger"})
    client = FakeResponsesClient(reply=VERDICT)
    assert run(client, same).cost_usd is not None
    assert run(client, other).cost_usd is None
    assert client.calls[1]["model"] == "bigger"


@pytest.mark.parametrize(
    ("row", "message"),
    [
        pytest.param({"model_answerable": False}, "refusals", id="refusal"),
        pytest.param({"cited_chunks": ["d#9"]}, "d#9", id="unknown-chunk"),
    ],
)
def test_rows_it_cannot_judge_fail_before_any_call(row: dict[str, Any], message: str) -> None:
    client = FakeResponsesClient(reply=VERDICT)
    with pytest.raises(ValueError, match=message):
        run(client, **row)
    assert client.calls == []


@pytest.mark.parametrize(
    ("client", "message"),
    [
        pytest.param(FakeResponsesClient(parsed=False), "no structured reply", id="unparsed"),
        pytest.param(FakeResponsesClient(reply=VERDICT, usage=False), "usage", id="no-usage"),
    ],
)
def test_unusable_replies_are_errors(client: FakeResponsesClient, message: str) -> None:
    with pytest.raises(JudgeError, match=message):
        run(client)


def test_settings_reject_a_judge_prompt_that_does_not_exist() -> None:
    with pytest.raises(ValueError, match="judge_v99"):
        Settings(_env_file=None, judge_prompt_version="v99")
