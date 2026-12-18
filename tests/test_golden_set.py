"""The golden set must stay consistent with the documents and the chunker."""

import re

import yaml

from evals.metrics import alternatives
from rag.chunking import chunk_document, load_documents
from rag.config import DEFAULT_DATASET_DIR
from tests.markers import requires_dataset

RETRIEVABLE = {"lookup", "table", "multi_doc", "reasoning"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


@requires_dataset
def test_every_evidence_string_lives_inside_one_chunk() -> None:
    """If chunking cut an evidence string in half, no retriever could ever find it."""
    qa = yaml.safe_load((DEFAULT_DATASET_DIR / "qa.yaml").read_text(encoding="utf-8"))
    chunks = [c for d in load_documents(DEFAULT_DATASET_DIR) for c in chunk_document(d)]
    texts = [norm(c.text) for c in chunks]
    for item in qa:
        if item["type"] in RETRIEVABLE:
            assert item["evidence"], f"{item['id']} has no evidence"
            for ev in (a for fact in item["evidence"] for a in alternatives(fact)):
                assert any(norm(ev) in t for t in texts), f"{item['id']}: {ev!r} not in any chunk"
        else:
            assert not item.get("evidence"), f"{item['id']} should not have evidence"


@requires_dataset
def test_evidence_strings_do_not_occur_in_other_documents() -> None:
    """A string shared with another filing would make the same chunk count for two questions.

    The metric ignores chunks from other documents, but an evidence string that also lives
    elsewhere is a sign the question is ambiguous across filings.
    """
    qa = yaml.safe_load((DEFAULT_DATASET_DIR / "qa.yaml").read_text(encoding="utf-8"))
    texts = {d.code: norm(d.text) for d in load_documents(DEFAULT_DATASET_DIR)}
    for item in qa:
        sources = {s.split()[0] for s in item.get("sources", [])}
        for ev in (a for fact in item.get("evidence") or [] for a in alternatives(fact)):
            elsewhere = [c for c, t in texts.items() if c not in sources and norm(ev) in t]
            assert not elsewhere, f"{item['id']}: {ev!r} also occurs in {elsewhere}"
