"""Test doubles: deterministic, no network, no services."""

import hashlib
import math
import re
from collections.abc import Sequence

from rag.chunking import Chunk
from rag.retrieval import SearchHit


class FakeEmbedder:
    """Hashes words into a fixed-size vector (a bag of words, L2-normalised).

    Texts sharing words get a high cosine similarity, so a vector store can be tested for
    "the closest chunk comes first" without calling any API.
    """

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]


class FakeRetriever:
    """In-memory retriever ranking by shared words. Records what was added."""

    name = "fake"

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.reset_calls = 0

    def reset(self) -> None:
        self.chunks.clear()
        self.reset_calls += 1

    def add(self, chunks: Sequence[Chunk]) -> int:
        for c in chunks:
            self.chunks[c.id] = c
        return len(chunks)

    def search(self, question: str, k: int) -> list[SearchHit]:
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        scored = [
            SearchHit(c, float(len(words & set(re.findall(r"[a-z0-9]+", c.text.lower())))))
            for c in self.chunks.values()
        ]
        return sorted(scored, key=lambda h: -h.score)[:k]
