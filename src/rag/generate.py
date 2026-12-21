"""Build the prompt from retrieved chunks and get a structured, cited answer from the LLM."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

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


@dataclass
class Answer:
    answerable: bool
    text: str  # what the model wrote; normally empty when not answerable
    cited: list[int]  # passage numbers the model listed, sorted, without duplicates
    invalid_citations: list[int]  # listed numbers with no such passage
    input_tokens: int
    output_tokens: int
    cost_usd: float | None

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


def answer(
    client: OpenAI,
    settings: Settings,
    question: str,
    hits: list[SearchHit],
) -> Answer:
    try:
        response = client.responses.parse(
            model=settings.openai_model,
            instructions=load_prompt("answer", settings.answer_prompt_version).text,
            input=build_input(question, hits),
            text_format=CitedAnswer,
            store=False,  # don't keep document content on OpenAI's side after the call
        )
    except ValidationError as error:  # e.g. the reply was cut off mid-JSON
        raise AnswerError(f"the reply did not match the schema: {error}") from error
    reply, usage = response.output_parsed, response.usage
    if reply is None:
        raise AnswerError("the model returned no structured reply")
    if usage is None:
        raise AnswerError("OpenAI response contained no usage data")
    cited = sorted(set(reply.citations))
    return Answer(
        answerable=reply.answerable,
        text=reply.answer.strip(),
        cited=cited,
        invalid_citations=[n for n in cited if not 1 <= n <= len(hits)],
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=cost(settings, usage.input_tokens, usage.output_tokens),
    )
