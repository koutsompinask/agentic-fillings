"""Regression check: did a change make retrieval worse on the held-out questions?

uv run python -m evals.regression             compare with the recorded baseline
uv run python -m evals.regression --update    record the current result as the baseline

It runs BM25 over the held-out questions: free, no API key, and deterministic for a given
index, so any drop is real, not noise. It catches what BM25 can see: chunking, dataset,
golden-set and index changes. It does not see the vector side, the re-ranker or answers; a
change to those needs the full eval. The baseline (`regression.yaml` beside the dataset)
records the settings and file hashes it was measured under; if they differ, the baseline
is not comparable and the command says so instead of passing or failing.

Exit code: 0 same or better, 1 worse, 2 not comparable or the index is not ready.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from evals import metadata
from evals.fusion_sweep import hit
from evals.metrics import RETRIEVAL_TYPES
from evals.split import select
from rag.config import Settings, load_settings_or_exit
from rag.retrieval import Retriever, build_retriever

BASELINE_FILE = "regression.yaml"
SPLIT = "held_out"
OK, WORSE, NOT_COMPARABLE = 0, 1, 2


def regression_settings(settings: Settings) -> Settings:
    """The settings the check always uses: BM25 only, no model call."""
    return settings.model_copy(update={"retriever": "bm25", "rerank": False})


def conditions(settings: Settings) -> dict[str, Any]:
    """What the numbers depend on; a baseline only applies when all of it is the same."""
    d = settings.dataset_dir
    return {
        "top_k": settings.top_k,
        "chunk": {
            "max_words": settings.chunk_max_words,
            "overlap": settings.chunk_overlap_words,
            "min_words": settings.chunk_min_words,
            "carry_headers": settings.chunk_carry_headers,
            "carry_units": settings.chunk_carry_units,
        },
        "per_company_search": settings.per_company_search,
        "qa_sha256": metadata.file_sha256(d / "qa.yaml"),
        "split_sha256": metadata.file_sha256(d / "split.yaml"),
        "documents_sha256": metadata.file_sha256(d / "documents.yaml"),
    }


def measure(settings: Settings, retriever: Retriever) -> dict[str, Any]:
    """Held-out hit@k per question type for the retriever."""
    everything = yaml.safe_load((settings.dataset_dir / "qa.yaml").read_text(encoding="utf-8"))
    questions = [
        q for q in select(everything, SPLIT, settings.dataset_dir) if q["type"] in RETRIEVAL_TYPES
    ]
    hits: Counter[str] = Counter()
    total: Counter[str] = Counter()
    missed = []
    for q in questions:
        found = hit(q, [h.chunk for h in retriever.search(q["question"], settings.top_k)])
        total[q["type"]] += 1
        hits[q["type"]] += found
        if not found:
            missed.append(q["id"])
    return {
        "hits": sum(hits.values()),
        "questions": sum(total.values()),
        "by_type": {t: f"{hits[t]}/{total[t]}" for t in sorted(total)},
        "missed": missed,
    }


def compare(
    baseline: dict[str, Any], now: dict[str, Any], current: dict[str, Any]
) -> tuple[int, str]:
    """Exit code and message for a measurement against the recorded baseline."""
    differing = sorted(k for k in current if baseline.get("conditions", {}).get(k) != current[k])
    if differing:
        return NOT_COMPARABLE, (
            f"baseline not comparable: {', '.join(differing)} changed since it was recorded. "
            "If the change is intended, run with --update and commit the new baseline."
        )
    before, after = baseline["hits"], now["hits"]
    fixed = sorted(set(baseline["missed"]) - set(now["missed"]))
    broke = sorted(set(now["missed"]) - set(baseline["missed"]))
    detail = f"held-out BM25 hit@{current['top_k']}: {after}/{now['questions']} (baseline {before})"
    if after < before:
        return WORSE, f"WORSE: {detail}\n  newly missed: {', '.join(broke) or '-'}"
    note = "same" if after == before else f"better by {after - before}"
    extra = f"\n  newly found: {', '.join(fixed)}" if fixed else ""
    extra += f"\n  newly missed: {', '.join(broke)}" if broke else ""
    hint = "\n  run with --update to record the better result" if after > before else ""
    return OK, f"OK ({note}): {detail}{extra}{hint}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.regression", description=__doc__)
    parser.add_argument("--update", action="store_true", help="record the current result")
    args = parser.parse_args(argv)
    settings = regression_settings(load_settings_or_exit())
    retriever = build_retriever(settings)
    live, expected = retriever.count(), metadata.expected_chunk_count(settings)
    stale = metadata.stale_index_warning(live, expected)
    if stale:
        print(f"index not ready: {stale}\n  run `uv run rag index` with BM25 (RETRIEVER=bm25)")
        return NOT_COMPARABLE
    now = measure(settings, retriever)
    current = conditions(settings)
    path: Path = settings.dataset_dir / BASELINE_FILE
    if args.update:
        record = {"retriever": "bm25", "split": SPLIT, "conditions": current, **now}
        path.write_text(
            "# Generated by `uv run python -m evals.regression --update`; never edit by hand.\n"
            + yaml.safe_dump(record, sort_keys=False),
            encoding="utf-8",
        )
        print(f"recorded {now['hits']}/{now['questions']} held-out hits in {path.name}")
        return OK
    if not path.exists():
        print(f"no baseline: run with --update to record one ({path.name})")
        return NOT_COMPARABLE
    code, message = compare(yaml.safe_load(path.read_text(encoding="utf-8")), now, current)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
