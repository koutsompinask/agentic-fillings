"""Re-ranking: a language model picks the best passages out of the retriever's top candidates.

The failure analysis (docs/evaluation.md) showed the right passage is usually in the top 20
but not in the top 5. The retriever returns `candidates` chunks; one structured call shows
them, numbered, with the question, and the model returns the numbers of the best `k`, best
first. Anything the model gets wrong (a number out of range, a repeat, an API error) is
ignored or falls back to the retriever's own order, and is counted, so a run shows how often.
"""

import logging
from collections.abc import Sequence

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError

from rag import generate
from rag.budget import Budget
from rag.chunking import Chunk
from rag.config import Settings
from rag.prompts import load_prompt
from rag.retrieval.base import Retriever, SearchHit

log = logging.getLogger(__name__)


class Choice(BaseModel):
    """The shape the model must reply in (OpenAI structured output)."""

    best: list[int] = Field(
        description="Numbers of the useful passages, best first, at most as many as requested."
    )


def valid_choice(numbers: Sequence[int], available: int, k: int) -> list[int]:
    """Zero-based indexes of the chosen passages: in range, no repeats, at most k."""
    chosen: list[int] = []
    for number in numbers:
        index = number - 1
        if 0 <= index < available and index not in chosen:
            chosen.append(index)
    return chosen[:k]


class RerankingRetriever:
    """Wraps a retriever; see the module docstring."""

    def __init__(
        self,
        inner: Retriever,
        client: OpenAI,
        settings: Settings,
        budget: Budget | None = None,
    ) -> None:
        self._inner = inner
        self._budget = budget
        self._client = client
        self._model = settings.rerank_model
        self._prompt = load_prompt("rerank", settings.rerank_prompt_version)
        self._candidates = settings.rerank_candidates
        self._settings = settings
        self.name = inner.name
        self.calls = self.fallbacks = self.input_tokens = self.output_tokens = 0

    @property
    def inner(self) -> Retriever:
        return self._inner

    def reset(self) -> None:
        self._inner.reset()

    def add(self, chunks: Sequence[Chunk]) -> int:
        return self._inner.add(chunks)

    def count(self) -> int:
        return self._inner.count()

    def cost_usd(self) -> float | None:
        return generate.cost(self._settings, self.input_tokens, self.output_tokens)

    def search(self, question: str, k: int) -> list[SearchHit]:
        hits = self._inner.search(question, max(self._candidates, k))
        if len(hits) <= 1:
            return hits[:k]
        order = self._choose(question, hits, k)
        chosen = [hits[i] for i in order]
        rest = [h for i, h in enumerate(hits) if i not in order]
        return (chosen + rest)[:k]

    def _choose(self, question: str, hits: Sequence[SearchHit], k: int) -> list[int]:
        passages = generate.format_passages([h.chunk for h in hits])
        if self._budget is not None:
            self._budget.check()  # BudgetExceeded is not caught below: it must stop the run
        self.calls += 1
        try:
            response = self._client.responses.parse(
                model=self._model,
                instructions=self._prompt.text,
                input=(
                    f"Question: {question}\n\nReturn at most {k} passages.\n\n"
                    f"Passages:\n\n{passages}"
                ),
                text_format=Choice,
                store=False,
            )
        except (OpenAIError, ValidationError) as error:
            log.warning("re-ranking failed, keeping the retriever's order: %s", error)
            self.fallbacks += 1
            return []
        if response.usage is not None:
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens
            if self._budget is not None:
                self._budget.charge(response.usage.input_tokens, response.usage.output_tokens)
        if response.output_parsed is None:
            self.fallbacks += 1
            return []
        order = valid_choice(response.output_parsed.best, len(hits), k)
        if not order:
            self.fallbacks += 1
        return order
