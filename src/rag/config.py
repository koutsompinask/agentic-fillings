"""Application settings, loaded and validated from environment variables and .env.

Precedence (highest first): environment variables, then the .env file, then the
defaults below. Invalid values fail at startup with a readable message instead of
surfacing later as an obscure error.
"""

from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parents[2]  # phase2/rag_v0
REPO_DIR = PROJECT_DIR.parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `OPENAI_PRICE_INPUT=` in .env means "not set"
        extra="ignore",
        frozen=True,
    )

    dataset_dir: Path = REPO_DIR / "data/tenders/foyle-ferry-2026"
    es_url: str = Field(default="http://localhost:9200", pattern=r"^https?://")
    es_index: str = Field(default="tender-chunks", min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)

    openai_api_key: SecretStr | None = None  # needed only for generation
    openai_model: str = "gpt-6-luna"
    openai_price_input: float | None = Field(default=None, ge=0)  # USD per 1M input tokens
    openai_price_output: float | None = Field(default=None, ge=0)  # USD per 1M output tokens

    @field_validator("dataset_dir")
    @classmethod
    def _dataset_must_exist(cls, value: Path) -> Path:
        if not (value / "documents.yaml").is_file():
            raise ValueError(f"no dataset found at {value} (missing documents.yaml)")
        return value

    @model_validator(mode="after")
    def _prices_come_in_pairs(self) -> Self:
        if (self.openai_price_input is None) != (self.openai_price_output is None):
            raise ValueError("set both OPENAI_PRICE_INPUT and OPENAI_PRICE_OUTPUT, or neither")
        return self


def load_settings() -> Settings:
    return Settings()


def load_settings_or_exit() -> Settings:
    """For command-line entry points: print a readable message instead of a traceback."""
    try:
        return load_settings()
    except ValidationError as exc:
        details = "\n".join(
            f"  {'.'.join(str(p) for p in e['loc']) or 'settings'}: {e['msg']}"
            for e in exc.errors()
        )
        raise SystemExit(f"Invalid configuration:\n{details}") from None
