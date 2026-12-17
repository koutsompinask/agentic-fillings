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


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--external",
        action="store_true",
        help="also run tests that call real, paid APIs (needs OPENAI_API_KEY in .env)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked `external` cost money, so they run only when asked for."""
    if config.getoption("--external"):
        return
    skip = pytest.mark.skip(reason="calls real paid APIs: pass --external to run")
    for item in items:
        if "external" in item.keywords:
            item.add_marker(skip)
