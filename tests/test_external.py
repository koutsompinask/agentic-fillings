"""Checks against the REAL OpenAI API, so the fakes cannot silently drift from it.

They cost a fraction of a cent and run only with `pytest --external`. The key is read from
`.env` (the isolation fixture clears the process environment).
"""

import math

import pytest

from rag.chunking import Chunk
from rag.config import Settings
from rag.embeddings import OpenAIEmbedder
from rag.generate import answer
from rag.openai_client import make_client
from rag.retrieval import SearchHit

pytestmark = pytest.mark.external


@pytest.fixture
def settings() -> Settings:
    s = Settings()
    if s.openai_api_key is None:
        pytest.skip("OPENAI_API_KEY is not set in .env")
    return s


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


def test_real_embeddings_have_the_shape_and_meaning_the_fakes_assume(settings: Settings) -> None:
    embedder = OpenAIEmbedder(
        make_client(settings), settings.embedding_model, settings.embedding_dimensions
    )
    question, paraphrase, unrelated = embedder.embed(
        [
            "When is the deadline for filing the annual report?",
            "Due date for submitting the yearly report",
            "The company opens new stores at Easter",
        ]
    )
    assert len(question) == settings.embedding_dimensions
    assert cosine(question, paraphrase) > cosine(question, unrelated)


def test_real_responses_api_returns_text_and_usage(settings: Settings) -> None:
    chunk = Chunk("d#0", "d", "D", "Doc", "Dates", 0, "The filing deadline is 15 January 2027.")
    result = answer(
        make_client(settings), settings, "When is the filing deadline?", [SearchHit(chunk, 1.0)]
    )
    assert result.answerable and result.cited == [1]
    assert result.text  # the wording is not asserted: it varies between calls
    assert result.input_tokens > 0 and result.output_tokens > 0
