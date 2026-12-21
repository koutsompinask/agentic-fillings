"""The judge reports, with a fake client: no network, no cost."""

import json
from pathlib import Path
from typing import Any

import pytest

from evals import judge_report
from evals.judge import Verdict
from evals.judge_report import judge_answer_row, summarize_run
from rag.chunking import Chunk
from rag.config import Settings
from tests.fakes import FakeResponsesClient
from tests.markers import requires_dataset

YES = Verdict(grounded_reasoning="g", grounded=True, correct_reasoning="c", correct=True)


def scored(label: bool, got: bool) -> dict[str, Any]:
    return {"label": {"correct": label}, "verdict": {"correct": got}}


def test_score_separates_bad_answers_caught_from_good_ones_failed() -> None:
    results = [scored(True, True), scored(True, False), scored(False, False), scored(False, True)]
    assert judge_report.score([*results, {"label": {"correct": True}}], "correct") == {
        "agreement": (2, 4),
        "caught": (1, 2),
        "false_alarms": (1, 2),
    }


@requires_dataset
def test_an_always_yes_judge_catches_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(judge_report, "PROJECT_DIR", tmp_path)
    client = FakeResponsesClient(reply=YES)

    path = judge_report.report_labels(client, Settings(_env_file=None))  # type: ignore[arg-type]

    assert path.parent == tmp_path / "results" / "judge"
    assert "# Judge report" in path.with_suffix(".md").read_text()
    meta, *rows = (json.loads(line) for line in path.read_text().splitlines())
    assert meta["metadata"]["prompt_version"] == "v1"
    assert len(rows) == len(client.calls) == 39
    assert judge_report.score(rows, "correct")["caught"] == (0, 15)
    assert judge_report.score(rows, "grounded")["caught"] == (0, 17)


@requires_dataset
def test_a_failed_call_is_recorded_and_the_run_carries_on() -> None:
    rows = judge_report.judge_labels(
        FakeResponsesClient(parsed=False),  # type: ignore[arg-type]
        Settings(_env_file=None),
    )
    assert len(rows) == 39 and all("JudgeError" in r["error"] for r in rows)
    assert "FAILED, not judged" in judge_report.summarize_labels(rows)


CHUNKS = {"d#0": Chunk("d#0", "d", "D", "Doc", "S", 0, "Sales were 5.")}


def judged(**changes: Any) -> tuple[dict[str, Any], FakeResponsesClient]:
    row = {
        "id": "s001",
        "type": "lookup",
        "hit": True,
        "question": "Sales?",
        "expected_answer": "5",
        "answer": "5.",
        "answerable": True,
        "cited": [1, 9],
        "passages": [{"id": "d#0", "text": "Sales were 5."}],
    } | changes
    client = FakeResponsesClient(reply=YES)
    result = judge_answer_row(client, Settings(_env_file=None), row, CHUNKS)  # type: ignore[arg-type]
    return result, client


def test_an_answer_is_judged_on_the_passages_it_cited() -> None:
    result, client = judged()
    assert (result["correct"], result["grounded"]) == (True, True)
    assert result["cited_chunks"] == ["d#0"]  # passage 9 does not exist
    assert "Sales were 5." in client.calls[0]["input"]


@pytest.mark.parametrize(("qtype", "correct"), [("unanswerable", True), ("lookup", False)])
def test_refusals_are_settled_without_a_call(qtype: str, correct: bool) -> None:
    result, client = judged(type=qtype, answerable=False)
    assert (result["correct"], result["grounded"]) == (correct, None)
    assert client.calls == []


def test_answering_an_unanswerable_question_is_wrong_whatever_the_judge_says() -> None:
    result, _ = judged(type="unanswerable", hit=None)
    assert result["correct"] is False


def test_changed_chunks_are_not_judged() -> None:
    result, client = judged(passages=[{"id": "d#0", "text": "Sales were 6."}])
    assert "changed" in result["error"] and client.calls == []


def test_summary_attributes_wrong_answers_by_whether_retrieval_hit() -> None:
    base = {"type": "lookup", "grounded": None, "correct": False}
    report = summarize_run([base | {"id": "a", "hit": False}, base | {"id": "b", "hit": True}])
    assert "wrong, retrieval: 1  a" in report
    assert "wrong, generation: 1  b" in report


@requires_dataset
def test_a_new_report_archives_the_previous_one_of_the_same_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(judge_report, "PROJECT_DIR", tmp_path)
    client = FakeResponsesClient(reply=YES)
    settings = Settings(_env_file=None)
    bigger = settings.model_copy(update={"judge_model": "bigger"})

    first = judge_report.report_labels(client, settings)  # type: ignore[arg-type]
    other = judge_report.report_labels(client, bigger)  # type: ignore[arg-type]
    last = judge_report.report_labels(client, settings)  # type: ignore[arg-type]

    out = tmp_path / "results" / "judge"
    assert sorted(out.glob("*.jsonl")) == sorted([other, last])
    archived = out / "archive" / "labels" / "gpt-6-luna-v1"
    assert (archived / first.name).exists()
    assert (archived / first.name).with_suffix(".md").exists()


def test_the_report_marks_wrong_rows_and_quotes_what_was_cited() -> None:
    result, _ = judged(type="unanswerable", hit=None)
    meta = {"judge_model": "m", "prompt_version": "v1", "answer_run": "eval-x.jsonl"}
    text = judge_report.markdown(meta, [result], CHUNKS, "SUMMARY")
    assert "## s001: wrong, generation" in text
    assert "> Sales were 5." in text and "SUMMARY" in text
