from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.config import Settings, load_settings_or_exit
from rag.openai_client import make_client

ENV_VARS = [
    "DATASET_DIR",
    "ES_URL",
    "ES_INDEX",
    "TOP_K",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "OPENAI_PRICE_INPUT",
    "OPENAI_PRICE_OUTPUT",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with none of our variables set."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def settings() -> Settings:
    return Settings(_env_file=None)  # ignore the developer's real .env


def test_defaults() -> None:
    s = settings()
    assert s.top_k == 5
    assert s.es_url == "http://localhost:9200"
    assert s.openai_api_key is None
    assert s.openai_price_input is None


def test_environment_overrides_defaults_and_converts_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOP_K", "8")
    monkeypatch.setenv("OPENAI_PRICE_INPUT", "0.10")
    monkeypatch.setenv("OPENAI_PRICE_OUTPUT", "0.50")
    s = settings()
    assert s.top_k == 8
    assert (s.openai_price_input, s.openai_price_output) == (0.10, 0.50)


def test_empty_value_means_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """`.env.example` ships `OPENAI_PRICE_INPUT=` with no value."""
    monkeypatch.setenv("OPENAI_PRICE_INPUT", "")
    monkeypatch.setenv("OPENAI_PRICE_OUTPUT", "")
    assert settings().openai_price_input is None


@pytest.mark.parametrize(
    ("name", "value"),
    [("TOP_K", "0"), ("TOP_K", "abc"), ("ES_URL", "localhost:9200"), ("OPENAI_PRICE_INPUT", "-1")],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    if name == "OPENAI_PRICE_INPUT":
        monkeypatch.setenv("OPENAI_PRICE_OUTPUT", "1")
    with pytest.raises(ValidationError):
        settings()


def test_prices_must_be_set_together(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_PRICE_INPUT", "0.10")
    with pytest.raises(ValidationError, match="both OPENAI_PRICE_INPUT"):
        settings()


def test_missing_dataset_is_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))
    with pytest.raises(ValidationError, match="documents.yaml"):
        settings()


def test_api_key_is_not_leaked_by_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    assert "sk-secret-value" not in repr(settings())


def test_generation_without_a_key_fails_with_a_clear_message() -> None:
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        make_client(settings())


def test_settings_are_immutable() -> None:
    with pytest.raises(ValidationError):
        settings().top_k = 9  # type: ignore[misc]


def test_dotenv_file_is_read_and_environment_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TOP_K=7\nES_INDEX=from-file\n")
    monkeypatch.setenv("TOP_K", "9")
    s = Settings(_env_file=env_file)
    assert s.es_index == "from-file"  # only in the file
    assert s.top_k == 9  # environment beats the file


def test_cli_prints_readable_message_for_invalid_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TOP_K", "0")
    with pytest.raises(SystemExit) as exc:
        load_settings_or_exit()
    assert "top_k" in str(exc.value)
    assert "Traceback" not in str(exc.value)
