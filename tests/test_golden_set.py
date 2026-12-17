"""The golden set must stay consistent with the documents and the chunker."""

import re
from pathlib import Path

import pytest
import yaml

from rag.chunking import chunk_document, load_documents
from tests.markers import SEC_DIR, TENDER_DIR, has_text

RETRIEVABLE = {"lookup", "table", "multi_doc", "reasoning"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


@pytest.mark.parametrize(
    "dataset_dir",
    [pytest.param(SEC_DIR, id="sec-10k"), pytest.param(TENDER_DIR, id="foyle-ferry")],
)
def test_every_evidence_string_lives_inside_one_chunk(dataset_dir: Path) -> None:
    """If chunking cut an evidence string in half, no retriever could ever find it."""
    if not has_text(dataset_dir):
        pytest.skip(f"documents not downloaded: see {dataset_dir.name}/README.md")
    qa = yaml.safe_load((dataset_dir / "qa.yaml").read_text(encoding="utf-8"))
    chunks = [c for d in load_documents(dataset_dir) for c in chunk_document(d)]
    texts = [norm(c.text) for c in chunks]
    for item in qa:
        if item["type"] in RETRIEVABLE:
            assert item["evidence"], f"{item['id']} has no evidence"
            for ev in item["evidence"]:
                assert any(norm(ev) in t for t in texts), f"{item['id']}: {ev!r} not in any chunk"
        else:
            assert not item.get("evidence"), f"{item['id']} should not have evidence"
