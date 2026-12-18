"""Rank fusion and the hybrid retriever, with in-memory retrievers."""

import pytest

from rag.chunking import Chunk
from rag.retrieval import SearchHit
from rag.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from tests.fakes import FakeRetriever


def hit(n: int, score: float = 0.0) -> SearchHit:
    return SearchHit(Chunk(f"c{n}", "d", "D", "Doc", "S", n, f"text {n}"), score)


def ids(hits: list[SearchHit]) -> list[str]:
    return [h.chunk.id for h in hits]


def test_a_chunk_ranked_well_by_both_beats_one_ranked_first_by_one() -> None:
    keyword = [hit(1), hit(2), hit(3)]
    semantic = [hit(4), hit(2), hit(5)]
    assert ids(reciprocal_rank_fusion([keyword, semantic]))[0] == "c2"


def test_chunks_appearing_in_both_rankings_are_listed_once() -> None:
    fused = reciprocal_rank_fusion([[hit(1), hit(2)], [hit(2), hit(1)]])
    assert sorted(ids(fused)) == ["c1", "c2"]


def test_uses_ranks_not_scores() -> None:
    huge = [hit(1, 9000.0), hit(2, 8000.0)]  # a BM25-like scale
    tiny = [hit(2, 0.31), hit(1, 0.30)]  # a cosine-like scale
    scores = {h.chunk.id: h.score for h in reciprocal_rank_fusion([huge, tiny])}
    assert scores["c1"] == pytest.approx(scores["c2"])  # symmetric ranks, equal fused scores


def test_fused_score_is_the_sum_of_reciprocal_ranks() -> None:
    fused = reciprocal_rank_fusion([[hit(1)], [hit(1)]], k=60)
    assert fused[0].score == pytest.approx(2 / 61)


def test_ties_are_broken_by_chunk_id() -> None:
    assert ids(reciprocal_rank_fusion([[hit(2)], [hit(1)]])) == ["c1", "c2"]


def test_empty_rankings_fuse_to_nothing() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


def chunk(n: int, text: str) -> Chunk:
    return Chunk(f"c{n}", "d", "D", "Doc", "S", n, text)


def test_hybrid_indexes_both_retrievers_and_resets_both() -> None:
    a, b = FakeRetriever(), FakeRetriever()
    hybrid = HybridRetriever(a, b)
    assert hybrid.add([chunk(1, "alpha"), chunk(2, "beta")]) == 2
    assert set(a.chunks) == set(b.chunks) == {"c1", "c2"}
    hybrid.reset()
    assert (a.reset_calls, b.reset_calls) == (1, 1)


def test_hybrid_searches_deeper_than_k_then_trims() -> None:
    class Spy(FakeRetriever):
        depth = 0

        def search(self, question: str, k: int) -> list[SearchHit]:
            self.depth = k
            return super().search(question, k)

    keyword, semantic = Spy(), Spy()
    hybrid = HybridRetriever(keyword, semantic, candidates=20)
    hybrid.add([chunk(i, f"word{i} common") for i in range(30)])
    assert len(hybrid.search("common", k=3)) == 3
    assert keyword.depth == semantic.depth == 20


def test_count_is_the_shared_count_and_a_mismatch_is_an_error() -> None:
    keyword, semantic = FakeRetriever(), FakeRetriever()
    both = HybridRetriever(keyword, semantic)
    both.add([chunk(1, "alpha"), chunk(2, "beta")])
    assert both.count() == 2
    keyword.reset()  # one index rebuilt without the other
    with pytest.raises(RuntimeError, match="different numbers"):
        both.count()
