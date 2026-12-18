"""What produced a results file: enough to tell two runs apart and to spot a stale index.

An eval queries whatever is *currently* in the search backends. If the index was built
with other chunk settings, or the dataset changed since, the numbers are valid for a
setup nobody wrote down. This module records the setup and checks the index against it.
"""

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from rag import chunking
from rag.config import PROJECT_DIR, Settings


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state(repo: Path = PROJECT_DIR) -> dict[str, Any]:
    """Commit and whether the working tree had uncommitted changes; None values outside git."""

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def expected_chunk_count(settings: Settings) -> int:
    """How many chunks the current settings produce from the dataset (no network, no cost)."""
    return sum(
        len(
            chunking.chunk_document(
                doc,
                max_words=settings.chunk_max_words,
                overlap_words=settings.chunk_overlap_words,
                min_words=settings.chunk_min_words,
            )
        )
        for doc in chunking.load_documents(settings.dataset_dir)
    )


def stale_index_warning(live: int, expected: int) -> str | None:
    """A warning when the index cannot have been built with the current settings.

    Equal counts do not prove the index is current (the text could have changed with the
    same number of chunks), but different counts prove it is not.
    """
    if live == expected:
        return None
    return (
        f"WARNING: the index holds {live} chunks but the current chunk settings and dataset "
        f"produce {expected}. It was probably built with other settings: run `rag index` "
        "(or point ES_INDEX / VECTOR_TABLE at the right index) before trusting these numbers."
    )


def run_metadata(settings: Settings, live_chunks: int, expected_chunks: int) -> dict[str, Any]:
    return {
        "retriever": settings.retriever,
        "top_k": settings.top_k,
        "chunk": {
            "max_words": settings.chunk_max_words,
            "overlap": settings.chunk_overlap_words,
            "min_words": settings.chunk_min_words,
        },
        "es_index_name": settings.es_index,
        "postgres_table_name": settings.vector_table,
        "hybrid": {"candidates": settings.hybrid_candidates, "rrf_k": settings.hybrid_rrf_k},
        "embedding_model": settings.embedding_model,
        "qa_sha256": file_sha256(settings.dataset_dir / "qa.yaml"),
        "live_chunks": live_chunks,
        "expected_chunks": expected_chunks,
        "index_matches_settings": live_chunks == expected_chunks,
        "git": git_state(),
    }
