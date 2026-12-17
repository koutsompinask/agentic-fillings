"""Shared pytest markers."""

import pytest

from rag.config import DEFAULT_DATASET_DIR

# Evaluated while pytest imports the test files, before any fixture runs, so it must not
# build `Settings`: that would read the developer's environment and `.env` and could fail
# collection. The tests that need the tender pack always use the default location.
requires_dataset = pytest.mark.skipif(
    not (DEFAULT_DATASET_DIR / "text").is_dir(),
    reason="tender pack not downloaded: see data/foyle-ferry-2026/README.md",
)
