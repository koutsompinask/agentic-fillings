from evals.metrics import doc_metrics, evidence_metrics, expected_codes


def test_expected_codes() -> None:
    assert expected_codes(['APPLE "Insurance"', "TESLA Item 1A"]) == {"APPLE", "TESLA"}


def test_doc_metrics() -> None:
    m = doc_metrics({"APPLE", "TESLA"}, ["AMAZON", "APPLE", "APPLE"])
    assert m == {"doc_hit": True, "doc_all_found": False, "doc_rr": 0.5}
    assert doc_metrics({"BOEING"}, ["APPLE"])["doc_hit"] is False


def test_evidence_hit_needs_every_string_and_ignores_case_and_spacing() -> None:
    chunks = ["Filing Date  |  4.00pm on\n15th January 2027", "unrelated"]
    assert evidence_metrics(["15th january 2027"], chunks)["hit"] is True
    m = evidence_metrics(["15th January 2027", "€250,000"], chunks)
    assert m["hit"] is False and m["evidence_found"] == "1/2"


def test_evidence_reciprocal_rank_uses_first_chunk_with_any_evidence() -> None:
    m = evidence_metrics(["alpha", "beta"], ["nothing", "has beta", "has alpha"])
    assert m["reciprocal_rank"] == 0.5


def test_right_document_but_wrong_chunk_is_a_doc_hit_but_not_an_evidence_hit() -> None:
    """The q01 case: same document retrieved, passage with the date is not."""
    assert doc_metrics({"APPLE"}, ["APPLE"])["doc_hit"] is True
    assert (
        evidence_metrics(["15th January 2027"], ["as specified on the title page"])["hit"] is False
    )
