from evals.metrics import doc_metrics, evidence_metrics, expected_codes


def test_expected_codes() -> None:
    assert expected_codes(['APPLE "Insurance"', "TESLA Item 1A"]) == {"APPLE", "TESLA"}


def test_doc_metrics() -> None:
    m = doc_metrics({"APPLE", "TESLA"}, ["AMAZON", "APPLE", "APPLE"])
    assert m == {"doc_hit": True, "doc_all_found": False, "doc_rr": 0.5}
    assert doc_metrics({"BOEING"}, ["APPLE"])["doc_hit"] is False


def test_evidence_hit_needs_every_string_and_ignores_case_and_spacing() -> None:
    chunks = ["Total net sales  |  478,834\n(in millions)", "unrelated"]
    assert evidence_metrics(["total net sales | 478,834"], chunks)["hit"] is True
    m = evidence_metrics(["Total net sales | 478,834", "Net income | 132,175"], chunks)
    assert m["hit"] is False and m["evidence_found"] == "1/2"


def test_evidence_reciprocal_rank_uses_first_chunk_with_any_evidence() -> None:
    m = evidence_metrics(["alpha", "beta"], ["nothing", "has beta", "has alpha"])
    assert m["reciprocal_rank"] == 0.5


def test_right_document_but_wrong_chunk_is_a_doc_hit_but_not_an_evidence_hit() -> None:
    """Same filing retrieved, but the passage holding the figure is not."""
    assert doc_metrics({"APPLE"}, ["APPLE"])["doc_hit"] is True
    assert (
        evidence_metrics(["Net income | 132,175"], ["Apple designs and sells phones"])["hit"]
        is False
    )


def test_a_matching_chunk_from_another_document_does_not_count() -> None:
    row = "Net income | 1,000"
    other = evidence_metrics([row], [row], ["TESLA"], {"APPLE"})
    assert other["hit"] is False and other["reciprocal_rank"] == 0.0
    own = evidence_metrics([row], ["unrelated", row], ["TESLA", "APPLE"], {"APPLE"})
    assert own["hit"] is True and own["reciprocal_rank"] == 0.5


def test_without_sources_every_chunk_counts() -> None:
    assert evidence_metrics(["alpha"], ["has alpha"])["hit"] is True


def test_any_statement_of_a_fact_satisfies_it_and_every_fact_is_still_needed() -> None:
    goodwill = ["Balance, ending | 71,264", "Goodwill | 71,264"]
    assert evidence_metrics([goodwill], ["Goodwill | 71,264 | 68,527"])["hit"] is True
    both = evidence_metrics([goodwill, "Net income | 5"], ["Goodwill | 71,264"])
    assert both["hit"] is False and both["evidence_found"] == "1/2"
