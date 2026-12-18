"""The contract every search backend implements."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag.chunking import Chunk


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk and its score. Scores are only comparable within one search."""

    chunk: Chunk
    score: float  # higher is better, for every backend


class Retriever(Protocol):
    """A searchable index of chunks. One implementation per search technique.

    Behaviour every implementation must satisfy is pinned by
    tests/test_retriever_contract.py.
    """

    name: str  # short label for reports, e.g. "bm25"

    def reset(self) -> None:
        """Remove all stored chunks and make sure an empty index exists."""

    def add(self, chunks: Sequence[Chunk]) -> int:
        """Store chunks so they are searchable when this returns. Returns how many.

        Adding a chunk whose id already exists replaces it (no duplicates).
        """

    def count(self) -> int:
        """How many chunks are stored now. Lets a run check it is querying the index it thinks."""

    def search(self, question: str, k: int) -> list[SearchHit]:
        """The best k chunks for the question, best first."""
