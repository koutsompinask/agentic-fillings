"""Shared pytest markers."""

from pathlib import Path

import pytest

from rag.config import DEFAULT_DATASET_DIR, PROJECT_DIR

TENDER_DIR = PROJECT_DIR / "data/foyle-ferry-2026"
SEC_DIR = DEFAULT_DATASET_DIR

# Evaluated while pytest imports the test files, before any fixture runs, so these must not
# build `Settings`: that would read the developer's environment and `.env` and could fail
# collection. The tests that need documents always use the default location.
requires_dataset = pytest.mark.skipif(
    not (DEFAULT_DATASET_DIR / "text").is_dir(),
    reason="documents not downloaded: see data/sec-10k/README.md",
)
requires_tender_pack = pytest.mark.skipif(
    not (TENDER_DIR / "text").is_dir(),
    reason="tender pack not downloaded: see data/foyle-ferry-2026/README.md",
)


def has_text(dataset_dir: Path) -> bool:
    return (dataset_dir / "text").is_dir()
