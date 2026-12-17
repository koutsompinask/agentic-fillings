"""Fixtures shared by every test file (pytest loads this module automatically)."""

import pytest

from rag.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with none of our settings in the environment.

    The names come from `Settings` itself, so a new setting is covered automatically.
    Without this, a variable exported in the developer's shell could change a test result.
    """
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
