import json
from pathlib import Path

import pytest

from evals.compare import compare, load_hits, mcnemar_exact, wilson_interval


def test_interval_contains_the_rate_and_narrows_with_more_questions() -> None:
    low15, high15 = wilson_interval(10, 15)
    low150, high150 = wilson_interval(100, 150)
    assert low15 < 10 / 15 < high15
    assert (high150 - low150) < (high15 - low15)


@pytest.mark.parametrize("k", [0, 20])
def test_interval_stays_inside_zero_and_one_at_the_extremes(k: int) -> None:
    low, high = wilson_interval(k, 20)
    assert 0.0 <= low <= high <= 1.0


def test_no_questions_gives_the_whole_range() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_known_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(20, 1) == pytest.approx(2 * 22 / 2**21)  # p < 0.001
    assert mcnemar_exact(1, 20) == mcnemar_exact(20, 1)  # symmetric


def test_compare_reports_rates_and_pairwise_tests() -> None:
    a = {"q1": True, "q2": True, "q3": False, "q4": False}
    b = {"q1": True, "q2": False, "q3": True, "q4": True}
    report = compare({"a": a, "b": b})
    assert "4 retrievable questions" in report
    assert "a" in report and "2/4" in report and "3/4" in report
    assert "only a 1, only b 2" in report


def test_compare_rejects_runs_over_different_questions() -> None:
    with pytest.raises(ValueError, match="same questions"):
        compare({"a": {"q1": True}, "b": {"q2": True}})


def test_load_hits_skips_unscored_questions(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    rows = [{"id": "q1", "hit": True}, {"id": "q2", "hit": False}, {"id": "q3"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert load_hits(path) == {"q1": True, "q2": False}
