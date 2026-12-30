"""Turning text into vectors."""

import logging
from collections.abc import Sequence
from typing import Protocol

from openai import OpenAI

log = logging.getLogger(__name__)


class Embedder(Protocol):
    """Maps texts to vectors of a fixed length. Similar meaning, similar vectors."""

    dimensions: int
    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order as the input."""


class OpenAIEmbedder:
    """Embeddings from the OpenAI API, sent in batches.

    The client comes from `make_client`, so it already has a timeout and retries 429/5xx
    with backoff. A failed batch raises: nothing is half-embedded and silently dropped.
    """

    # The API accepts up to 2048 inputs and 300k tokens per request. A 250-word chunk is
    # about 350 tokens, so 100 per request stays far below both limits. The indexer embeds
    # one document at a time (5-63 chunks), so a document usually takes one request instead
    # of one per chunk; a smaller batch also loses less work to a failed request.
    BATCH_SIZE = 100

    def __init__(self, client: OpenAI, model: str, dimensions: int) -> None:
        self._client = client
        self._model = model
        self.model = model
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if any(not t.strip() for t in texts):
            raise ValueError("cannot embed an empty text (the API rejects it)")
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = list(texts[start : start + self.BATCH_SIZE])
            response = self._client.embeddings.create(
                model=self._model, input=batch, dimensions=self.dimensions
            )
            # Sort by `index` rather than trusting the order of the response.
            items = sorted(response.data, key=lambda item: item.index)
            if len(items) != len(batch):
                raise RuntimeError(f"asked for {len(batch)} embeddings, got {len(items)}")
            vectors.extend(item.embedding for item in items)
            tokens += response.usage.total_tokens
        if vectors and len(vectors[0]) != self.dimensions:
            raise RuntimeError(
                f"{self._model} returned {len(vectors[0])} dimensions, expected {self.dimensions}"
            )
        log.info("embedded %d texts with %s, %d tokens", len(texts), self._model, tokens)
        return vectors
