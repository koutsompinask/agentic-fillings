"""The golden set must stay consistent with the documents and the chunker."""

import re

import yaml

from rag.chunking import chunk_document, load_documents
from rag.config import load_settings
from tests.markers import requires_dataset

RETRIEVABLE = {"lookup", "table", "multi_doc", "reasoning"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


@requires_dataset
def test_every_evidence_string_lives_inside_one_chunk() -> None:
    """If chunking cut an evidence string in half, no retriever could ever find it."""
    settings = load_settings()
    qa = yaml.safe_load((settings.dataset_dir / "qa.yaml").read_text(encoding="utf-8"))
    chunks = [c for d in load_documents(settings.dataset_dir) for c in chunk_document(d)]
    texts = [norm(c.text) for c in chunks]
    for item in qa:
        if item["type"] in RETRIEVABLE:
            assert item["evidence"], f"{item['id']} has no evidence"
            for ev in item["evidence"]:
                assert any(norm(ev) in t for t in texts), f"{item['id']}: {ev!r} not in any chunk"
        else:
            assert not item.get("evidence"), f"{item['id']} should not have evidence"
