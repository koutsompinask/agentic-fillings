import json
from pathlib import Path

import pytest

from evals import runner
from evals.archive import config_folder
from evals.checks import answer_status, check_answer, latency_line, summarize
from rag.config import Settings
from tests.fakes import FakeResponsesClient, FakeRetriever
from tests.test_run_metadata import index_fully, make_dataset


@pytest.mark.parametrize(
    ("answerable", "text", "status"),
    [
        pytest.param(True, "5 billion", "answered", id="answer"),
        pytest.param(False, "", "refused", id="refusal"),
        pytest.param(False, "Probably 5 billion.", "mixed", id="guess-while-refusing"),
        pytest.param(True, "", "empty", id="answerable-but-empty"),
    ],
)
def test_answer_status(answerable: bool, text: str, status: str) -> None:
    assert answer_status(answerable, text) == status


def test_an_unanswerable_question_needs_a_clean_refusal() -> None:
    assert check_answer(False, "", [], [], "unanswerable")["refusal_correct"] is True
    assert check_answer(False, "5", [], [], "unanswerable")["refusal_correct"] is False
    assert check_answer(False, "", [], [], "lookup")["refusal_correct"] is None


def test_citation_checks() -> None:
    assert check_answer(True, "5 billion.", [], [], "lookup")["uncited"] is True
    assert check_answer(False, "", [], [], "lookup")["uncited"] is False  # nothing to cite
    assert check_answer(True, "5.", [9], [9], "lookup")["invalid_citation"] is True


def test_summary_attributes_refusals_to_retrieval_or_generation() -> None:
    def row(i: str, qtype: str, answerable: bool, hit: bool | None) -> dict[str, object]:
        text = "It is 5." if answerable else ""
        base = {"id": i, "type": qtype} | check_answer(answerable, text, [1], [], qtype)
        return base if hit is None else base | {"hit": hit}

    report = "\n".join(
        summarize(
            [
                row("s1", "lookup", False, True),
                row("s2", "lookup", False, False),
                row("s3", "unanswerable", True, None),
                row("s4", "unanswerable", False, None),
            ]
        )
    )
    assert "unanswerable refused: 1/2   not refused: s3" in report
    assert "answerable refused: 2/2" in report
    assert "(generation failure): s1" in report
    assert "(retrieval failure): 1" in report


def test_latency_line_reports_median_and_tail() -> None:
    assert latency_line([1.0, 2.0, 9.0]) == "  latency per answer: median 2.0s, p95 9.0s"


def test_an_answer_run_records_checks_passages_and_the_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATASET_DIR", str(make_dataset(tmp_path / "data")))
    settings = Settings(_env_file=None)
    fake = FakeRetriever()
    index_fully(fake, settings)
    client = FakeResponsesClient("w5 is there.", citations=[1])
    monkeypatch.setattr(runner, "build_retriever", lambda s, b=None: fake)
    monkeypatch.setattr(runner, "make_client", lambda s: client)
    monkeypatch.setattr(runner, "PROJECT_DIR", tmp_path)

    path = runner.run(settings, with_answers=True)

    meta, row = (json.loads(line) for line in path.read_text().splitlines())
    assert meta["metadata"]["generation"]["prompt_version"] == "v1"
    assert meta["metadata"]["generation"]["model"] == settings.openai_model
    assert row["status"] == "answered" and row["latency_s"] >= 0
    assert row["passages"][0]["text"]
    assert "**Cited passage [1]**" in path.with_suffix(".md").read_text()


def test_a_free_run_does_not_displace_a_paid_answer_run() -> None:
    base = {
        "retriever": "bm25",
        "top_k": 5,
        "chunk": {"max_words": 1, "overlap": 0, "min_words": 1},
    }
    answers = base | {"generation": {"model": "m", "prompt_version": "v1"}}
    assert config_folder(base) != config_folder(answers)


def test_a_failed_call_is_recorded_and_the_run_carries_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATASET_DIR", str(make_dataset(tmp_path / "data")))
    settings = Settings(_env_file=None)
    fake = FakeRetriever()
    index_fully(fake, settings)
    monkeypatch.setattr(runner, "build_retriever", lambda s, b=None: fake)
    monkeypatch.setattr(runner, "make_client", lambda s: FakeResponsesClient(parsed=False))
    monkeypatch.setattr(runner, "PROJECT_DIR", tmp_path)

    path = runner.run(settings, with_answers=True)

    row = json.loads(path.read_text().splitlines()[1])
    assert "AnswerError" in row["error"] and "answer" not in row
    assert row["hit"] is True  # the retrieval result survives
