"""Build the prompt from retrieved chunks and get a structured, cited answer from the LLM."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from rag import calculator
from rag.budget import Budget
from rag.chunking import Chunk
from rag.config import Settings
from rag.prompts import load_prompt
from rag.retrieval import SearchHit

# What the user reads when the model reports that the passages do not hold the answer.
REFUSAL = "The documents provided do not state this."


class CitedAnswer(BaseModel):
    """The shape the model must reply in (OpenAI structured output).

    It guarantees the shape, not the truth: a well-formed reply can still be wrong. The
    descriptions are sent to the model with the schema, so they are part of the prompt.
    """

    answerable: bool = Field(description="True only if the passages contain the answer.")
    answer: str = Field(description="The answer. Empty when answerable is false.")
    citations: list[int] = Field(
        description="Numbers of the passages that support the answer. Empty when not answerable."
    )


SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(CitedAnswer.model_json_schema(), sort_keys=True).encode()
).hexdigest()


class AnswerError(RuntimeError):
    """The model returned nothing usable (no parsed reply or no usage data)."""


# The model may ask for several calculations in its one tool round; more than this is ignored.
MAX_TOOL_CALLS = 5


@dataclass
class ToolCall:
    """One calculation the model asked for, kept so a run shows what the model computed."""

    expression: str
    result: str  # the number, or "error: ..." when the call was refused


@dataclass
class Answer:
    answerable: bool
    text: str  # what the model wrote; normally empty when not answerable
    cited: list[int]  # passage numbers the model listed, sorted, without duplicates
    invalid_citations: list[int]  # listed numbers with no such passage
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def display(self) -> str:
        return self.text if self.answerable else REFUSAL


def format_passages(chunks: Sequence[Chunk]) -> str:
    """Numbered passages with their document and section. The judge uses this too, so it
    sees a passage the way the answering model did."""
    return "\n\n".join(
        f"[{n}] {c.doc_title} | section: {c.section or '-'}\n{c.text}"
        for n, c in enumerate(chunks, start=1)
    )


def build_input(question: str, hits: list[SearchHit]) -> str:
    passages = format_passages([h.chunk for h in hits])
    return f"Context passages:\n\n{passages}\n\nQuestion: {question}"


def cost(settings: Settings, input_tokens: int, output_tokens: int) -> float | None:
    if settings.openai_price_input is None or settings.openai_price_output is None:
        return None
    return (
        input_tokens * settings.openai_price_input + output_tokens * settings.openai_price_output
    ) / 1_000_000


def _item_field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _as_input_item(item: Any) -> Any:
    """A response output item in the form the API accepts back as input.

    The SDK adds fields of its own to parsed items (a function call carries
    `parsed_arguments`), and the API rejects unknown fields with a 400. So a function call is
    rebuilt from the fields the API documents; found by the first real tool round, which the
    fake client could not reproduce.
    """
    if _item_field(item, "type") == "function_call":
        return {
            "type": "function_call",
            "call_id": _item_field(item, "call_id"),
            "name": _item_field(item, "name"),
            "arguments": _item_field(item, "arguments"),
        }
    return item if isinstance(item, dict) else item.model_dump(exclude_unset=True)


def _call(
    client: OpenAI,
    settings: Settings,
    budget: Budget | None,
    model_input: Any,
    tools: list[dict[str, Any]],
) -> Any:
    """One structured call: ask the budget first, report the tokens after."""
    if budget is not None:
        budget.check()
    extra: dict[str, Any] = {"tools": tools} if tools else {}
    try:
        response = client.responses.parse(
            model=settings.openai_model,
            instructions=load_prompt("answer", settings.answer_prompt_version).text,
            input=model_input,
            text_format=CitedAnswer,
            store=False,  # don't keep document content on OpenAI's side after the call
            **extra,
        )
    except ValidationError as error:  # e.g. the reply was cut off mid-JSON
        raise AnswerError(f"the reply did not match the schema: {error}") from error
    if response.usage is None:
        raise AnswerError("OpenAI response contained no usage data")
    if budget is not None:
        budget.charge(response.usage.input_tokens, response.usage.output_tokens)
    return response


def answer(
    client: OpenAI,
    settings: Settings,
    question: str,
    hits: list[SearchHit],
    budget: Budget | None = None,
) -> Answer:
    """Answer from the passages. With `settings.calculator` the model may ask for calculations
    once: they are run here and the model is called a second time, without tools, to write the
    answer. There is no loop, so a run makes at most two calls per question."""
    if len(question) > settings.max_question_chars:
        raise AnswerError(
            f"the question has {len(question)} characters; the limit is "
            f"{settings.max_question_chars} (MAX_QUESTION_CHARS)"
        )
    model_input = build_input(question, hits)
    tools = [calculator.TOOL_DEFINITION] if settings.calculator else []
    response = _call(client, settings, budget, model_input, tools)
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    tool_calls: list[ToolCall] = []

    requested = [i for i in response.output if _item_field(i, "type") == "function_call"]
    if requested and tools:
        results = []
        for item in requested[:MAX_TOOL_CALLS]:
            arguments = str(_item_field(item, "arguments") or "")
            result = calculator.run_tool_call(str(_item_field(item, "name")), arguments)
            results.append(
                {
                    "type": "function_call_output",
                    "call_id": _item_field(item, "call_id"),
                    "output": result,
                }
            )
            tool_calls.append(ToolCall(expression=_expression(arguments), result=result))
        follow_up = [
            {"role": "user", "content": model_input},
            *[_as_input_item(i) for i in response.output],
            *results,
        ]
        response = _call(client, settings, budget, follow_up, [])  # no tools: no second round
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens

    reply = response.output_parsed
    if reply is None:
        raise AnswerError("the model returned no structured reply")
    cited = sorted(set(reply.citations))
    return Answer(
        answerable=reply.answerable,
        text=reply.answer.strip(),
        cited=cited,
        invalid_citations=[n for n in cited if not 1 <= n <= len(hits)],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost(settings, input_tokens, output_tokens),
        tool_calls=tool_calls,
    )


def _expression(arguments: str) -> str:
    """The expression from a tool call's JSON arguments, for the record (never evaluated)."""
    try:
        value = json.loads(arguments).get("expression", "")
    except (json.JSONDecodeError, AttributeError):
        return arguments[:200]
    return str(value)[:200]
