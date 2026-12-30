"""LLM judge for generated answers: is an answer correct, and is it grounded?

Only answers are judged. Refusals are checked by code (evals/checks.py).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from rag import chunking, generate
from rag.budget import Budget
from rag.chunking import Chunk
from rag.config import Settings
from rag.prompts import load_prompt


class Verdict(BaseModel):
    """The shape the judge must reply in (OpenAI structured output).

    Field order is deliberate: the model writes them in this order, so each reason comes
    before its verdict. Groundedness comes first, so it is decided before the judge has
    compared the answer with the expected one. The descriptions are sent to the model
    with the schema, so they are part of the prompt.
    """

    grounded_reasoning: str = Field(
        description="Each claim in the model answer and where the passages support it, or not."
    )
    grounded: bool = Field(description="True only if the passages support every claim.")
    correct_reasoning: str = Field(
        description="How the model answer compares with the expected answer."
    )
    correct: bool = Field(description="True if the model answer conveys the expected fact.")


class JudgeError(RuntimeError):
    """The judge returned nothing usable (no parsed reply or no usage data)."""


@dataclass
class Judgement:
    verdict: Verdict
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


def load_chunks(settings: Settings) -> dict[str, Chunk]:
    """Every chunk of the dataset by id, built with the current chunk settings.

    Ids only point at the same text while the settings and documents are those the
    answers were produced with.
    """
    return {
        chunk.id: chunk
        for doc in chunking.load_documents(settings.dataset_dir)
        for chunk in chunking.chunk_document(
            doc,
            max_words=settings.chunk_max_words,
            overlap_words=settings.chunk_overlap_words,
            min_words=settings.chunk_min_words,
            carry_headers=settings.chunk_carry_headers,
            carry_units=settings.chunk_carry_units,
        )
    }


def build_input(
    question: str, expected_answer: str, model_answer: str, passages: list[Chunk]
) -> str:
    return (
        f"Question: {question}\n\n"
        f"Expected answer: {expected_answer}\n\n"
        f"Model answer: {model_answer}\n\n"
        f"Cited passages:\n\n{generate.format_passages(passages) or '(none)'}"
    )


def judge(
    client: OpenAI,
    settings: Settings,
    row: Mapping[str, Any],
    chunks: Mapping[str, Chunk],
    budget: Budget | None = None,
) -> Judgement:
    """Judge one answered row, shaped like those in labels.yaml.

    Only the question, the two answers and the cited chunks reach the model: any label
    already on the row (`correct`, `grounded`, `note`) is never sent.
    """
    if not row["model_answerable"]:
        raise ValueError(f"{row['id']}: refusals are checked by code, not judged")
    missing = [i for i in row["cited_chunks"] if i not in chunks]
    if missing:
        raise ValueError(f"{row['id']}: cited chunks not in the dataset: {', '.join(missing)}")
    if budget is not None:
        budget.check()
    try:
        response = client.responses.parse(
            model=settings.judge_model,
            instructions=load_prompt("judge", settings.judge_prompt_version).text,
            input=build_input(
                row["question"],
                row["expected_answer"],
                row["model_answer"],
                [chunks[i] for i in row["cited_chunks"]],
            ),
            text_format=Verdict,
            store=False,
        )
    except ValidationError as error:
        raise JudgeError(f"the reply did not match the schema: {error}") from error
    verdict, usage = response.output_parsed, response.usage
    if verdict is None:
        raise JudgeError("the judge returned no structured reply")
    if usage is None:
        raise JudgeError("OpenAI response contained no usage data")
    if budget is not None:
        budget.charge(usage.input_tokens, usage.output_tokens)
    # The configured prices are the answer model's, so another model's cost is unknown.
    priced = settings.judge_model == settings.openai_model
    return Judgement(
        verdict=verdict,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=generate.cost(settings, usage.input_tokens, usage.output_tokens)
        if priced
        else None,
    )
