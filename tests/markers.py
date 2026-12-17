"""Shared pytest markers."""

import pytest

from rag.config import load_settings

requires_dataset = pytest.mark.skipif(
    not (load_settings().dataset_dir / "text").is_dir(),
    reason="tender pack not downloaded: see data/foyle-ferry-2026/README.md",
)
