"""The development / held-out split: deterministic, stratified, frozen, and in step with qa.yaml."""

from pathlib import Path
from typing import Any

import yaml

from evals import split as split_module
from evals.split import FRACTION, add_new, initial_split, load_split, score, select, write_split
from rag.config import DEFAULT_DATASET_DIR


def questions(n_by_type: dict[str, int]) -> list[dict[str, Any]]:
    return [{"id": f"{t}{i:03}", "type": t} for t, n in n_by_type.items() for i in range(n)]


def test_score_is_fixed_and_spread_over_zero_to_one() -> None:
    assert score("s001") == score("s001") != score("s002")
    values = [score(f"s{i:03}") for i in range(400)]
    assert all(0 <= v < 1 for v in values)
    assert 0.2 < sum(v < FRACTION for v in values) / 400 < 0.4


def test_initial_split_is_stratified_and_partitions_the_questions() -> None:
    qs = questions({"lookup": 60, "table": 30, "multi_doc": 5})
    result = initial_split(qs)
    everyone = {q["id"] for q in qs}
    assert set(result["development"]) | set(result["held_out"]) == everyone
    assert not set(result["development"]) & set(result["held_out"])
    held = set(result["held_out"])
    for kind, n in {"lookup": 60, "table": 30, "multi_doc": 5}.items():
        assert sum(i.startswith(kind) and i in held for i in everyone) == round(n * FRACTION)


def test_initial_split_ignores_the_order_questions_arrive_in() -> None:
    qs = questions({"lookup": 20, "table": 10})
    assert initial_split(qs) == initial_split(list(reversed(qs)))


def test_new_questions_never_move_existing_ones() -> None:
    qs = questions({"lookup": 40})
    frozen = initial_split(qs)
    more = qs + [{"id": f"new{i:03}", "type": "lookup"} for i in range(60)]
    grown = add_new(frozen, more)
    assert set(frozen["development"]) <= set(grown["development"])
    assert set(frozen["held_out"]) <= set(grown["held_out"])
    assert {i for i in grown["held_out"] if i.startswith("new")} == {
        f"new{i:03}" for i in range(60) if score(f"new{i:03}") < FRACTION
    }
    assert add_new(grown, more) == grown  # nothing new, nothing changes


def test_write_split_creates_then_only_extends(tmp_path: Path) -> None:
    qa = tmp_path / "qa.yaml"
    qa.write_text(yaml.safe_dump(questions({"lookup": 30})), encoding="utf-8")
    path, assigned = write_split(tmp_path)
    first = path.read_text(encoding="utf-8")
    assert assigned == 30 and first.startswith("# Development / held-out split")
    assert write_split(tmp_path) == (path, 0) and path.read_text(encoding="utf-8") == first

    qa.write_text(yaml.safe_dump(questions({"lookup": 35})), encoding="utf-8")
    _, assigned = write_split(tmp_path)
    assert assigned == 5
    assert set(load_split(tmp_path)["development"]) >= set(
        initial_split(questions({"lookup": 30}))["development"]
    )


def test_the_committed_split_covers_exactly_the_golden_set() -> None:
    """Fails when a question is added to qa.yaml without running `python -m evals.split`."""
    qa = yaml.safe_load((DEFAULT_DATASET_DIR / "qa.yaml").read_text(encoding="utf-8"))
    saved = load_split()
    ids = saved["development"] + saved["held_out"]
    assert sorted(ids) == sorted(q["id"] for q in qa)
    assert len(ids) == len(set(ids))
    assert split_module.SPLIT_FILE == "split.yaml"


def test_select_returns_one_part_in_the_original_order(tmp_path: Path) -> None:
    qs = questions({"lookup": 30})
    (tmp_path / "qa.yaml").write_text(yaml.safe_dump(qs), encoding="utf-8")
    write_split(tmp_path)
    held = select(qs, "held_out", tmp_path)
    dev = select(qs, "development", tmp_path)
    assert [q["id"] for q in held] == sorted(q["id"] for q in held)
    assert len(held) + len(dev) == len(select(qs, "all", tmp_path)) == 30
    assert not {q["id"] for q in held} & {q["id"] for q in dev}
