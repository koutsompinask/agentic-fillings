"""The regression check's decision: same or better passes, worse fails, other conditions refuse."""

from typing import Any

from evals.regression import NOT_COMPARABLE, OK, WORSE, compare

CONDITIONS: dict[str, Any] = {"top_k": 5, "qa_sha256": "a", "chunk": {"max_words": 250}}


def baseline(hits: int = 10, missed: tuple[str, ...] = ("s1", "s2")) -> dict[str, Any]:
    return {"hits": hits, "missed": list(missed), "conditions": CONDITIONS}


def now(hits: int, missed: tuple[str, ...]) -> dict[str, Any]:
    return {"hits": hits, "questions": 12, "missed": list(missed)}


def test_the_same_result_passes() -> None:
    code, message = compare(baseline(), now(10, ("s1", "s2")), CONDITIONS)
    assert code == OK and message.startswith("OK (same)")


def test_a_better_result_passes_and_suggests_recording_it() -> None:
    code, message = compare(baseline(), now(11, ("s2",)), CONDITIONS)
    assert code == OK and "better by 1" in message and "newly found: s1" in message
    assert "--update" in message


def test_fewer_hits_fail_and_name_the_newly_missed_questions() -> None:
    code, message = compare(baseline(), now(9, ("s1", "s2", "s7")), CONDITIONS)
    assert code == WORSE and "newly missed: s7" in message


def test_a_swap_with_the_same_count_passes_but_is_reported() -> None:
    code, message = compare(baseline(), now(10, ("s1", "s9")), CONDITIONS)
    assert code == OK and "newly found: s2" in message and "newly missed: s9" in message


def test_changed_conditions_are_not_comparable() -> None:
    changed = {**CONDITIONS, "qa_sha256": "b"}
    code, message = compare(baseline(), now(12, ()), changed)
    assert code == NOT_COMPARABLE and "qa_sha256" in message and "--update" in message
