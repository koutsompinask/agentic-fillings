"""Checks on generated answers that code can make, before any judge or human looks.

They say nothing about whether an answer is correct. They say whether the model refused,
whether refusing was plausible, and whether its citations are usable.
"""

from collections.abc import Sequence
from typing import Any

UNANSWERABLE = "unanswerable"


def answer_status(answerable: bool, text: str) -> str:
    """'answered', 'refused', 'mixed' (refused but wrote an answer) or 'empty'."""
    if answerable:
        return "answered" if text else "empty"
    return "mixed" if text else "refused"


def check_answer(
    answerable: bool,
    text: str,
    cited: list[int],
    invalid_citations: list[int],
    question_type: str,
) -> dict[str, Any]:
    status = answer_status(answerable, text)
    return {
        "status": status,
        # Only meaningful for unanswerable questions: anything but a clean refusal fails.
        "refusal_correct": status == "refused" if question_type == UNANSWERABLE else None,
        "uncited": status == "answered" and not cited,
        "invalid_citation": bool(invalid_citations),
    }


def _ids(rows: Sequence[dict[str, Any]]) -> str:
    return ", ".join(r["id"] for r in rows) or "none"


def summarize(rows: Sequence[dict[str, Any]]) -> list[str]:
    """Report lines for the answered rows.

    A refusal on an answerable question is split by whether retrieval hit: with the evidence
    in the prompt it is a generation failure, without it the model behaved as asked and the
    failure is retrieval's.
    """
    unanswerable = [r for r in rows if r["type"] == UNANSWERABLE]
    answerable = [r for r in rows if r["type"] != UNANSWERABLE]
    refused = [r for r in answerable if r["status"] == "refused"]
    missed = [r for r in refused if r["hit"]]
    return [
        f"  unanswerable refused: {sum(r['refusal_correct'] for r in unanswerable)}"
        f"/{len(unanswerable)}   not refused: "
        f"{_ids([r for r in unanswerable if not r['refusal_correct']])}",
        f"  answerable refused: {len(refused)}/{len(answerable)}",
        f"    evidence was retrieved (generation failure): {_ids(missed)}",
        f"    evidence was not retrieved (retrieval failure): {len(refused) - len(missed)}",
        f"  refused but wrote an answer: {_ids([r for r in rows if r['status'] == 'mixed'])}",
        f"  answerable but empty: {_ids([r for r in rows if r['status'] == 'empty'])}",
        f"  invalid citations: {_ids([r for r in rows if r['invalid_citation']])}",
        f"  uncited answers: {_ids([r for r in rows if r['uncited']])}",
    ]


def latency_line(seconds: Sequence[float]) -> str:
    ordered = sorted(seconds)
    median = ordered[len(ordered) // 2]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return f"  latency per answer: median {median:.1f}s, p95 {p95:.1f}s"
