"""The saved passages must cover the labels, so a new chunker cannot change what they mean."""

from evals.label_passages import cited_ids, load_passages
from rag.config import DEFAULT_DATASET_DIR


def test_every_cited_chunk_has_its_saved_text() -> None:
    saved = load_passages(DEFAULT_DATASET_DIR)
    assert set(cited_ids(DEFAULT_DATASET_DIR)) == set(saved)
    for chunk_id, chunk in saved.items():
        assert chunk.id == chunk_id and chunk_id.startswith(f"{chunk.doc_id}#")
        assert chunk.text.strip()
