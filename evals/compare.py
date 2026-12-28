"""Compare eval runs: Wilson confidence intervals and exact paired (McNemar) tests.

    uv run python -m evals.compare results/eval-A.jsonl results/eval-B.jsonl ...

Runs must cover the same questions. A question is scored 1 if its `hit` is true.
With a few dozen questions most differences between retrievers are within noise, so
this prints the interval next to every rate and a p-value next to every pairing.
"""

import json
import math
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (well behaved for small n and extremes)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value for 'A and B hit equally often' from the discordant pairs.

    Only questions where exactly one run hit carry information: `only_a` is how many A
    alone got, `only_b` how many B alone got.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n  # P(X <= k), X ~ Binomial(n, 1/2)
    return float(min(1.0, 2 * tail))


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_hits(path: Path) -> dict[str, bool]:
    """Question id -> hit, for the retrievable questions of one run."""
    return {r["id"]: bool(r["hit"]) for r in _rows(path) if "hit" in r}


def load_metadata(path: Path) -> dict[str, Any]:
    """The run's metadata record; empty for files written before it existed."""
    for row in _rows(path):
        if "metadata" in row:
            meta: dict[str, Any] = row["metadata"]
            return meta
    return {}


def compare(runs: dict[str, dict[str, bool]]) -> str:
    ids = set.intersection(*(set(h) for h in runs.values()))
    if any(set(h) != ids for h in runs.values()):
        raise ValueError("runs do not cover the same questions")
    n = len(ids)
    lines = [f"{n} retrievable questions", ""]
    for name, hits in runs.items():
        k = sum(hits.values())
        low, high = wilson_interval(k, n)
        lines.append(f"{name:<28} {k:>3}/{n}  {k / n:5.1%}  95% CI {low:.0%}-{high:.0%}")
    lines.append("")
    for (name_a, a), (name_b, b) in combinations(runs.items(), 2):
        only_a = sum(1 for i in ids if a[i] and not b[i])
        only_b = sum(1 for i in ids if b[i] and not a[i])
        p = mcnemar_exact(only_a, only_b)
        lines.append(
            f"{name_a} vs {name_b}: only {name_a} {only_a}, only {name_b} {only_b}, p={p:.3f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    paths = [Path(p) for p in (sys.argv[1:] if argv is None else argv)]
    if len(paths) < 2:
        print(__doc__)
        return 2
    shas = {load_metadata(p).get("qa_sha256") for p in paths}
    if len(shas) > 1:
        print("WARNING: these runs used different versions of qa.yaml (or predate the metadata)\n")
    splits = {load_metadata(p).get("split", "all") for p in paths}
    if len(splits) > 1:
        print(f"WARNING: these runs cover different parts of the golden set: {sorted(splits)}\n")
    stale = [p.stem for p in paths if load_metadata(p).get("index_matches_settings") is False]
    if stale:
        print(f"WARNING: the index did not match the settings for: {', '.join(stale)}\n")
    print(compare({p.stem: load_hits(p) for p in paths}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
