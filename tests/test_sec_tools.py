"""The dataset tools: pure functions and the fakes-in, files-out paths. No network, no API."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools.sec_10k import dataset, edgar, extract, questions
from tools.sec_10k.text import norm, numbers

# ---- text helpers -------------------------------------------------------------------------


def test_numbers_strip_thousands_separators() -> None:
    assert numbers("Net sales were $1,234.5 million, up 15%") == {"1234.5", "15"}


def test_norm_ignores_case_and_whitespace() -> None:
    assert norm("  Total   Net\nSales ") == "total net sales"


# ---- EDGAR submissions --------------------------------------------------------------------

SUBMISSIONS: dict[str, Any] = {
    "name": "EXAMPLE CORP",
    "filings": {
        "recent": {
            "form": ["8-K", "10-K", "10-Q", "10-K"],
            "accessionNumber": ["0-1", "0000000001-26-000007", "0-3", "0000000001-25-000002"],
            "primaryDocument": ["a.htm", "ex-20260101.htm", "c.htm", "ex-20250101.htm"],
            "filingDate": ["2026-03-01", "2026-02-01", "2026-01-01", "2025-02-01"],
            "reportDate": ["", "2025-12-31", "", "2024-12-31"],
        }
    },
}


def test_latest_10k_is_the_first_one_listed() -> None:
    filing = edgar.find_latest_10k("example", 42, SUBMISSIONS)
    assert filing.filed == "2026-02-01"
    assert filing.report_date == "2025-12-31"
    assert filing.url == (
        "https://www.sec.gov/Archives/edgar/data/42/000000000126000007/ex-20260101.htm"
    )


def test_company_without_a_10k_is_an_error() -> None:
    only_8k = {"name": "X", "filings": {"recent": {"form": ["8-K"]}}}
    with pytest.raises(LookupError):
        edgar.find_latest_10k("x", 1, only_8k)


@pytest.mark.parametrize("value", ["", "just-a-name", "   "])
def test_user_agent_must_carry_a_contact(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", value)
    with pytest.raises(SystemExit):
        edgar.user_agent()


def test_user_agent_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "demo contact@example.org")
    assert edgar.user_agent() == "demo contact@example.org"


# ---- HTML to text -------------------------------------------------------------------------

HTML = b"""
<html><body>
<ix:header><p>hidden metadata</p></ix:header>
<script>var x = 1;</script>
<div>Table of Contents</div>
<p>Item 7. Management's Discussion</p>
<table>
  <tr><td>Total net sales</td><td>$</td><td>478,834</td><td>15</td><td>%</td></tr>
  <tr><td>Net income</td><td>(</td><td>93,736</td><td>)</td></tr>
</table>
<div>42</div>
</body></html>
"""


def test_tables_become_pipe_separated_rows_without_formatting_cells() -> None:
    text, n_tables = extract.html_to_text(HTML)
    assert n_tables == 1
    assert "Total net sales | 478,834 | 15" in text
    assert "Net income | 93,736" in text


def test_hidden_metadata_scripts_and_page_furniture_are_dropped() -> None:
    text, _ = extract.html_to_text(HTML)
    assert "hidden metadata" not in text
    assert "var x" not in text
    assert "Table of Contents" not in text
    assert "42" not in text.splitlines()  # a bare page number
    assert "Item 7. Management's Discussion" in text


# ---- question candidates and gates --------------------------------------------------------


def test_parse_candidates_takes_the_json_list_out_of_chatty_replies() -> None:
    reply = 'Sure!\n[{"question": "q", "answer": "a"}]\nHope that helps.'
    assert questions.parse_candidates(reply) == [{"question": "q", "answer": "a"}]


@pytest.mark.parametrize("reply", ["no json here", "[not json]", '{"a": 1}', "[1, 2]"])
def test_parse_candidates_returns_nothing_for_unusable_replies(reply: str) -> None:
    assert questions.parse_candidates(reply) == []


PASSAGE = "Total net sales | 478,834 | 416,161 | 391,035 and more words around it"


def candidate(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "company": "apple",
        "passage": PASSAGE,
        "question": "What were Apple's total net sales in fiscal 2026?",
        "answer": "$478,834 million",
        "evidence": "Total net sales | 478,834 | 416,161 | 391,035",
    }
    return {**base, **overrides}


def test_a_good_candidate_passes_every_gate() -> None:
    c = questions.apply_gates(candidate(), {"apple"}, set())
    assert c["g_evidence"] and c["g_company"] and c["g_unique"] and c["g_answer_in_passage"]


@pytest.mark.parametrize(
    ("overrides", "gate"),
    [
        pytest.param(
            {"evidence": "Total net sales | 1 | 2 | 3"}, "g_evidence", id="invented-evidence"
        ),
        pytest.param({"evidence": "short"}, "g_evidence", id="evidence-too-short"),
        pytest.param({"question": "What were total net sales?"}, "g_company", id="no-company"),
        pytest.param(
            {"answer": "$999,999 million"}, "g_answer_in_passage", id="answer-not-in-text"
        ),
    ],
)
def test_each_gate_catches_its_own_failure(overrides: dict[str, Any], gate: str) -> None:
    assert questions.apply_gates(candidate(**overrides), {"apple"}, set())[gate] is False


def test_duplicate_questions_are_caught() -> None:
    seen: set[str] = set()
    first = questions.apply_gates(candidate(), {"apple"}, seen)
    second = questions.apply_gates(candidate(), {"apple"}, seen)
    assert first["g_unique"] and not second["g_unique"]


def fake_ask(reply_text: str) -> questions.Ask:
    return lambda prompt: questions.Reply(reply_text, 10, 5)


def test_round_trip_passes_when_a_reader_reproduces_the_numbers() -> None:
    c = questions.apply_gates(candidate(), {"apple"}, set())
    reply = questions.round_trip(c, fake_ask("It was $478,834 million."))
    assert c["g_roundtrip"] is True and reply is not None


def test_round_trip_fails_when_the_reader_gets_other_numbers() -> None:
    c = questions.apply_gates(candidate(), {"apple"}, set())
    questions.round_trip(c, fake_ask("About 300 billion dollars."))
    assert c["g_roundtrip"] is False


def test_round_trip_is_skipped_without_figures_or_without_a_passing_gate() -> None:
    c = questions.apply_gates(candidate(answer="Cupertino"), {"apple"}, set())
    assert questions.round_trip(c, fake_ask("x")) is None
    assert c["g_roundtrip"] is None


def test_eligible_chunks_split_tables_from_prose() -> None:
    from rag.chunking import Chunk

    def chunk(text: str) -> Chunk:
        return Chunk("d#0", "d", "D", "Doc", "", 0, text)

    table = chunk(" | ".join(f"cell {i},000" for i in range(1, 9)) + " " + "word " * 80)
    prose = chunk("Revenue grew 12% to 5,000 and costs fell 3% " + "word " * 80)
    tiny = chunk("1 2 3 4")
    tables, texts = questions.eligible_chunks([table, prose, tiny])
    assert tables == [table] and texts == [prose]


# ---- building the golden set --------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "value"),
    [("1 + 2 * 3", 7), ("(1 + 2) * 3", 9), ("10 / 4", 2.5), ("(5 - 3) / 4 * 100", 50)],
)
def test_evaluate_does_arithmetic(expression: str, value: float) -> None:
    assert dataset.evaluate(expression) == value


@pytest.mark.parametrize("expression", ["__import__('os')", "2 ** 8", "abs(-1)", "x + 1"])
def test_evaluate_refuses_anything_but_plain_arithmetic(expression: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        dataset.evaluate(expression)


def test_check_calc_accepts_a_correct_calculation() -> None:
    calc = {"expr": "(478834 - 416161) / 416161 * 100", "digits": 1, "value": 15.1}
    assert dataset.check_calc("q", ["478,834 | 416,161"], calc) == []


def test_check_calc_catches_a_wrong_value_and_a_number_missing_from_evidence() -> None:
    calc = {"expr": "(478834 - 400000) / 416161", "digits": 2, "value": 0.5}
    problems = dataset.check_calc("q", ["478,834 | 416,161"], calc)
    assert any("mismatch" in p for p in problems)
    assert any("400000" in p for p in problems)


def test_check_evidence_distinguishes_missing_from_split_across_chunks() -> None:
    texts = {"APPLE": "alpha beta gamma delta"}
    chunks = {"APPLE": ["alpha beta", "gamma delta"]}
    entry = {"question": "q", "sources": ["APPLE"], "evidence": ["alpha beta"]}
    assert dataset.check_evidence(entry, texts, chunks) == []
    split = {**entry, "evidence": ["beta gamma"]}
    assert "split across chunks" in dataset.check_evidence(split, texts, chunks)[0]
    missing = {**entry, "evidence": ["omega"]}
    assert "not in source text" in dataset.check_evidence(missing, texts, chunks)[0]


def test_reviewed_candidates_drop_rejects_and_apply_rewrites() -> None:
    candidates = [
        {"company": "apple", "question": "q0", "answer": "a0", "evidence": "row | 1"},
        {"company": "apple", "question": "q1", "answer": "a1", "evidence": "sentence"},
        {"company": "tesla", "question": "q2", "answer": "a2", "evidence": "text"},
    ]
    review = {
        0: {"verdict": "accept"},
        1: {"verdict": "reject"},
        2: {"verdict": "rewrite", "question": "better q2"},
    }
    kept = dataset.reviewed_candidates(candidates, review)
    assert [(k["question"], k["answer"], k["type"]) for k in kept] == [
        ("q0", "a0", "table"),
        ("better q2", "a2", "lookup"),
    ]
    assert kept[1]["sources"] == ["TESLA"]


def test_build_writes_a_verified_golden_set(tmp_path: Path) -> None:
    text = (
        "Heading\n"
        + " ".join(f"w{i}" for i in range(100))
        + "\nTotal net sales | 478,834 | 416,161\n"
    )
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / "apple.txt").write_text(text, encoding="utf-8")
    manifest = [
        {"company": "apple", "name": "Apple Inc.", "report_date": "2026-09-26", "url": "https://x"}
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    row = {
        "company": "apple",
        "question": "q",
        "answer": "a",
        "evidence": "Total net sales | 478,834",
    }
    (tmp_path / "candidates.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "review.yaml").write_text(yaml.safe_dump([{"index": 0, "verdict": "accept"}]))
    hand = [
        {
            "id": "h01",
            "type": "reasoning",
            "question": "growth?",
            "answer": "15.1%",
            "sources": ["APPLE"],
            "evidence": ["Total net sales | 478,834 | 416,161"],
            "calc": {"expr": "(478834 - 416161) / 416161 * 100", "digits": 1, "value": 15.1},
        }
    ]
    (tmp_path / "handwritten.yaml").write_text(yaml.safe_dump(hand))

    dataset.build(tmp_path)

    qa = yaml.safe_load((tmp_path / "qa.yaml").read_text())
    assert [q["id"] for q in qa] == ["s001", "s002"]
    assert qa[1]["calc"] == "(478834 - 416161) / 416161 * 100"
    docs = yaml.safe_load((tmp_path / "documents.yaml").read_text())
    assert docs[0]["code"] == "APPLE"


def test_build_refuses_evidence_that_is_not_in_the_text(tmp_path: Path) -> None:
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / "apple.txt").write_text("some other text entirely\n" * 5)
    manifest = [{"company": "apple", "name": "Apple", "report_date": "d", "url": "u"}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    row = {"company": "apple", "question": "q", "answer": "a", "evidence": "invented sentence here"}
    (tmp_path / "candidates.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "review.yaml").write_text(yaml.safe_dump([{"index": 0, "verdict": "accept"}]))
    (tmp_path / "handwritten.yaml").write_text("[]")
    with pytest.raises(dataset.DatasetError, match="not in source text"):
        dataset.build(tmp_path)
    assert not (tmp_path / "qa.yaml").exists()  # nothing half-written
