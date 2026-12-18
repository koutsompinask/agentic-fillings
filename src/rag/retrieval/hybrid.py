"""Hybrid search: keyword (BM25) and semantic (vector) results merged into one ranking."""

from collections.abc import Sequence

from rag.chunking import Chunk
from rag.retrieval.base import Retriever, SearchHit


def reciprocal_rank_fusion(rankings: Sequence[Sequence[SearchHit]], k: int = 60) -> list[SearchHit]:
    """Merge several rankings of chunks into one, using ranks only.

    Each ranking gives a chunk `1 / (k + rank)` (rank starts at 1); a chunk's fused score
    is the sum over the rankings that contain it. BM25 scores (unbounded) and cosine
    similarities (0-1) are on different scales, so they cannot simply be added; ranks can.
    A chunk both rankings like beats a chunk only one ranks first. `k` damps the gap between
    adjacent ranks (60 is the value from the original paper and the common default).
    Ties are broken by chunk id so results are deterministic.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + 1.0 / (k + rank)
            chunks[hit.chunk.id] = hit.chunk
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [SearchHit(chunks[cid], scores[cid]) for cid in ordered]


class HybridRetriever:
    """Runs two retrievers and fuses their rankings with reciprocal rank fusion.

    Each retriever is asked for `candidates` results, more than the final `k`: a chunk one
    ranks 8th and the other 12th can still end up near the top once fused.
    """

    name = "hybrid"

    def __init__(
        self,
        keyword: Retriever,
        semantic: Retriever,
        candidates: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self._retrievers = (keyword, semantic)
        self._candidates = candidates
        self._rrf_k = rrf_k

    def reset(self) -> None:
        for r in self._retrievers:
            r.reset()

    def add(self, chunks: Sequence[Chunk]) -> int:
        counts = {r.add(chunks) for r in self._retrievers}
        if len(counts) != 1:  # the two indexes must hold the same chunks
            raise RuntimeError(f"retrievers stored different numbers of chunks: {counts}")
        return counts.pop()

    def count(self) -> int:
        counts = {r.count() for r in self._retrievers}
        if len(counts) != 1:  # one index was rebuilt or truncated without the other
            raise RuntimeError(f"retrievers hold different numbers of chunks: {counts}")
        return counts.pop()

    def search(self, question: str, k: int) -> list[SearchHit]:
        depth = max(self._candidates, k)
        rankings = [r.search(question, depth) for r in self._retrievers]
        return reciprocal_rank_fusion(rankings, self._rrf_k)[:k]
