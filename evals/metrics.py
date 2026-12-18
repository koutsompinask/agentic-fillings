"""Retrieval metrics: pure functions, no I/O, easy to unit-test.

Retrieval is scored at chunk level with the `evidence` strings in qa.yaml: a
question is a hit only if every evidence string appears in some retrieved chunk of
one of the question's source documents, i.e. the passages needed to answer were
actually retrieved. The coarser document-level score (right document, any chunk) is
kept for comparison: it overstates quality, because the right filing says nothing
about whether the right passage came with it.
"""

import re
from typing import Any

# Question types where retrieval has something to find. "unanswerable" questions are
# judged on the generated answer instead (it must refuse).
RETRIEVAL_TYPES = frozenset({"lookup", "table", "multi_doc", "reasoning"})


def expected_codes(sources: list[str]) -> set[str]:
    """'TESLA Item 1A' -> 'TESLA'."""
    return {s.split()[0] for s in sources}


def doc_metrics(expected: set[str], retrieved_codes: list[str]) -> dict[str, Any]:
    """Coarse: did any retrieved chunk come from the right document?"""
    ranks = [i for i, code in enumerate(retrieved_codes, start=1) if code in expected]
    return {
        "doc_hit": bool(ranks),
        "doc_all_found": expected <= set(retrieved_codes),
        "doc_rr": 1 / ranks[0] if ranks else 0.0,
    }


# One fact the answer needs: an exact quote, or several quotes that each state the same fact
# (a figure often appears both in a statement and in a note).
Evidence = str | list[str]


def alternatives(fact: Evidence) -> list[str]:
    return [fact] if isinstance(fact, str) else fact


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def evidence_metrics(
    evidence: list[Evidence],
    chunk_texts: list[str],
    chunk_codes: list[str] | None = None,
    sources: set[str] | None = None,
) -> dict[str, Any]:
    """Strict: do the retrieved chunks contain the facts needed to answer?

    hit              every fact appears in some retrieved chunk (any one of its quotes)
    evidence_found   how many of the facts were found (partial credit)
    reciprocal_rank  1 / rank of the first chunk containing any evidence (0 if none)

    When `chunk_codes` (the document code of each retrieved chunk) and `sources` (the
    documents the answer lives in) are given, a chunk from another document never counts,
    even if it happens to contain the same string: a figure like "Net income | 1,000"
    can appear in two filings, and only one of them answers the question.
    """
    chunks = [
        _norm(t) if sources is None or chunk_codes is None or code in sources else ""
        for t, code in zip(chunk_texts, chunk_codes or [""] * len(chunk_texts), strict=True)
    ]
    facts = [[_norm(a) for a in alternatives(e)] for e in evidence]
    found = sum(any(n in c for n in fact for c in chunks) for fact in facts)
    needles = [n for fact in facts for n in fact]
    first = next((i for i, c in enumerate(chunks, start=1) if any(n in c for n in needles)), None)
    return {
        "hit": found == len(facts),
        "evidence_found": f"{found}/{len(facts)}",
        "reciprocal_rank": 1 / first if first else 0.0,
    }
