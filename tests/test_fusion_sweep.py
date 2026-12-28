"""The offline fusion sweep: its fusion must agree with the app's, and the grid must rank."""

from evals.fusion_sweep import compare, fuse, sweep
from rag.chunking import Chunk
from rag.retrieval.base import SearchHit
from rag.retrieval.hybrid import reciprocal_rank_fusion


def hits(*ids: str) -> list[SearchHit]:
    return [SearchHit(Chunk(i, "d", "D", "Doc", "", n, i), 1.0) for n, i in enumerate(ids)]


def test_equal_weights_give_the_apps_own_fusion() -> None:
    keyword, semantic = hits("a", "b", "c", "d"), hits("c", "a", "e", "b")
    expected = [h.chunk.id for h in reciprocal_rank_fusion([keyword, semantic], k=60)]
    assert [c.id for c in fuse([keyword, semantic], [1, 1], 60, depth=20)] == expected


def test_depth_cuts_each_ranking_and_a_weight_favours_one() -> None:
    keyword, semantic = hits("a", "b"), hits("b", "a")
    assert [c.id for c in fuse([keyword, semantic], [1, 1], 60, depth=1)] == ["a", "b"]
    assert [c.id for c in fuse([keyword, semantic], [1, 3], 60, depth=2)][0] == "b"


def test_compare_counts_the_questions_only_one_side_hits() -> None:
    a, b = {"q1": True, "q2": True, "q3": False}, {"q1": True, "q2": False, "q3": True}
    assert compare(a, b)[:2] == (1, 1)


def test_sweep_ranks_settings_best_first() -> None:
    question = {"id": "q", "evidence": ["alpha"], "sources": ["D"]}
    good = [SearchHit(Chunk("d#0", "d", "D", "Doc", "", 0, "alpha beta"), 1.0)]
    bad = [SearchHit(Chunk("d#1", "d", "D", "Doc", "", 1, "gamma"), 1.0)]
    results = sweep([question], {"q": (bad, good)})
    assert results[0][1] == 1 and ("bm25 only", 0) in results
    assert [r[1] for r in results] == sorted((r[1] for r in results), reverse=True)
