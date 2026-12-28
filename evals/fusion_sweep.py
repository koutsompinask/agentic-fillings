"""Sweep the settings of rank fusion offline, from cached rankings (about $0.0003 per run).

uv run python -m evals.fusion_sweep --split development     the grid, best first
uv run python -m evals.fusion_sweep --split held_out        only to decide a finished change

BM25 and vector rankings are fetched once per question (the only paid part: one query
embedding each), then every combination of candidate depth, RRF `k` and vector weight is
scored with the eval's own hit metric. Picking the best of ~125 settings overstates it, so
read the plateaus, not the maximum, and confirm a pre-declared choice on held-out once.
`weight` is a sweep-only extra: the app's `HybridRetriever` weights both rankings equally.
"""

import argparse
import itertools
from collections.abc import Callable, Sequence
from typing import Any

import yaml

from evals.compare import mcnemar_exact
from evals.metrics import RETRIEVAL_TYPES, evidence_metrics, expected_codes
from evals.split import SPLITS, select
from rag.chunking import Chunk
from rag.config import Settings, load_settings_or_exit
from rag.retrieval.base import SearchHit

DEPTHS = (5, 10, 20, 30, 50)
RRF_KS = (5, 20, 60, 200)
WEIGHTS = (1, 1.5, 2, 3, 5)

Ranking = Sequence[SearchHit]


def fuse(rankings: Sequence[Ranking], weights: Sequence[float], k: int, depth: int) -> list[Chunk]:
    """Weighted reciprocal rank fusion over the first `depth` hits of each ranking."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, hit in enumerate(ranking[:depth], start=1):
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + weight / (k + rank)
            chunks[hit.chunk.id] = hit.chunk
    return [chunks[i] for i in sorted(scores, key=lambda i: (-scores[i], i))]


def fusion_of(weight: float, k: int, depth: int) -> Callable[[Ranking, Ranking], Sequence[Chunk]]:
    return lambda keyword, semantic: fuse([keyword, semantic], [1, weight], k, depth)


def hit(item: dict[str, Any], top: Sequence[Chunk]) -> bool:
    metrics = evidence_metrics(
        item["evidence"],
        [c.text for c in top],
        [c.doc_code for c in top],
        expected_codes(item["sources"]),
    )
    return bool(metrics["hit"])


def score(
    questions: Sequence[dict[str, Any]],
    rankings: dict[str, tuple[Ranking, Ranking]],
    choose: Callable[[Ranking, Ranking], Sequence[Chunk]],
    top_k: int = 5,
) -> dict[str, bool]:
    return {q["id"]: hit(q, choose(*rankings[q["id"]])[:top_k]) for q in questions}


def compare(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    only_a = sum(a[i] and not b[i] for i in a)
    only_b = sum(b[i] and not a[i] for i in a)
    return only_a, only_b, mcnemar_exact(only_a, only_b)


def sweep(
    questions: Sequence[dict[str, Any]], rankings: dict[str, tuple[Ranking, Ranking]]
) -> list[tuple[str, int]]:
    results = [
        ("bm25 only", sum(score(questions, rankings, lambda b, v: [h.chunk for h in b]).values())),
        (
            "vector only",
            sum(score(questions, rankings, lambda b, v: [h.chunk for h in v]).values()),
        ),
    ]
    for depth, k, weight in itertools.product(DEPTHS, RRF_KS, WEIGHTS):
        hits = score(questions, rankings, fusion_of(weight, k, depth))
        results.append((f"depth {depth} k {k} vector-weight {weight}", sum(hits.values())))
    return sorted(results, key=lambda r: -r[1])


def fetch_rankings(
    settings: Settings, questions: Sequence[dict[str, Any]]
) -> dict[str, tuple[Ranking, Ranking]]:
    from rag.retrieval.factory import _bm25, _vector  # noqa: PLC0415

    keyword, semantic = _bm25(settings), _vector(settings)
    depth = max(DEPTHS)
    return {
        q["id"]: (keyword.search(q["question"], depth), semantic.search(q["question"], depth))
        for q in questions
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.fusion_sweep", description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="development")
    parser.add_argument("--top", type=int, default=14, help="how many settings to print")
    args = parser.parse_args(argv)
    settings = load_settings_or_exit()
    everything = yaml.safe_load((settings.dataset_dir / "qa.yaml").read_text(encoding="utf-8"))
    questions = [
        q
        for q in select(everything, args.split, settings.dataset_dir)
        if q["type"] in RETRIEVAL_TYPES
    ]
    print(f"{len(questions)} questions ({args.split}), embed_context={settings.embed_context}")
    for name, hits in sweep(questions, fetch_rankings(settings, questions))[: args.top]:
        print(f"{hits:>4}/{len(questions)}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
