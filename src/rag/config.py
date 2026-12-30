"""Application settings, loaded and validated from environment variables and .env.

Precedence (highest first): environment variables, then the .env file, then the
defaults below. Invalid values fail at startup with a readable message instead of
surfacing later as an obscure error.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag.prompts import load_prompt

RetrieverName = Literal["bm25", "vector", "hybrid"]

PROJECT_DIR = Path(__file__).resolve().parents[2]  # repository root
DEFAULT_DATASET_DIR = PROJECT_DIR / "data/sec-10k"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `OPENAI_PRICE_INPUT=` in .env means "not set"
        extra="ignore",
        frozen=True,
    )

    dataset_dir: Path = DEFAULT_DATASET_DIR
    es_url: str = Field(default="http://localhost:9200", pattern=r"^https?://")
    es_index: str = Field(default="chunks", min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    # Longest question accepted (characters). Without a limit one request can carry a book and be
    # billed for it (OWASP LLM10); the longest golden question is about 250 characters.
    max_question_chars: int = Field(default=2000, ge=1)

    retriever: RetrieverName = "bm25"
    hybrid_candidates: int = Field(
        default=10, ge=1, le=200
    )  # asked from each retriever; 10 not 20 after the 2026-12-28 sweep
    hybrid_rrf_k: int = Field(default=60, ge=1)
    # One search per company named in the question (retrieval/per_company.py). On by default
    # since 2026-12-28: `multi_doc` hit 2/12 -> 9/12 on development (docs/evaluation.md).
    per_company_search: bool = True
    database_url: SecretStr = SecretStr("postgresql://rag:rag@localhost:5433/rag")  # local dev only
    # SQL identifiers cannot be bound as parameters, so restrict them to a safe shape.
    vector_table: str = Field(default="chunks", pattern=r"^[a-z_][a-z0-9_]{0,62}$")
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=1, le=3072)
    # Embed "<document title> | <section>" in front of each chunk (kept 2026-12-28: +19 points of
    # hit@5 for vector on development, see docs/evaluation.md). False gives the plain index;
    # use its own VECTOR_TABLE for an ablation, and `rag index` again after changing it.
    embed_context: bool = True

    chunk_max_words: int = Field(default=250, ge=20)
    chunk_overlap_words: int = Field(default=40, ge=0)
    chunk_min_words: int = Field(default=80, ge=1)
    # Repeat a table's header lines at the top of each of its chunks, and put the nearest unit
    # statement ("(in millions)") on table chunks without one. On by default since 2026-12-28:
    # small, consistent gain on tables, no harm seen (docs/evaluation.md, experiments 3 and 4).
    # False gives the plain chunks; use its own ES_INDEX and VECTOR_TABLE for an ablation.
    chunk_carry_headers: bool = True
    chunk_carry_units: bool = True

    openai_api_key: SecretStr | None = None  # needed only for generation
    openai_model: str = "gpt-6-luna"
    answer_prompt_version: str = Field(default="v1", pattern=r"^v\d+$")
    judge_model: str = "gpt-6-luna"
    # A model picks the best `top_k` of the retriever's top candidates (retrieval/rerank.py). On by
    # default since 2026-12-28: hit@5 174 -> 192 on development, 76 -> 83 on held-out. It needs
    # an API key and costs about $0.001 per question; without a key it is skipped with a warning
    # (see `reranking`), so the free retrieval-only eval still runs.
    rerank: bool = True
    rerank_model: str = "gpt-6-luna"
    rerank_candidates: int = Field(default=20, ge=5, le=50)
    rerank_prompt_version: str = Field(default="v1", pattern=r"^v\d+$")
    judge_prompt_version: str = Field(default="v1", pattern=r"^v\d+$")
    # One tool, `calculate` (rag/calculator.py): the model may ask for arithmetic on figures
    # from the passages, once per question. Off until measured (docs/evaluation.md).
    calculator: bool = False
    # Stop a run (answers, re-ranking, judging) once this much has been spent; needs the prices
    # below, because tokens are converted to dollars with them. None = no ceiling.
    max_run_cost_usd: float | None = Field(default=None, gt=0)
    openai_price_input: float | None = Field(default=None, ge=0)  # USD per 1M input tokens
    openai_price_output: float | None = Field(default=None, ge=0)  # USD per 1M output tokens

    @field_validator("dataset_dir")
    @classmethod
    def _dataset_must_exist(cls, value: Path) -> Path:
        if not (value / "documents.yaml").is_file():
            raise ValueError(f"no dataset found at {value} (missing documents.yaml)")
        return value

    @field_validator("answer_prompt_version")
    @classmethod
    def _prompt_must_exist(cls, value: str) -> str:
        try:
            load_prompt("answer", value)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from error
        return value

    @field_validator("judge_prompt_version")
    @classmethod
    def _judge_prompt_must_exist(cls, value: str) -> str:
        try:
            load_prompt("judge", value)
        except FileNotFoundError as error:
            raise ValueError(str(error)) from error
        return value

    @property
    def reranking(self) -> bool:
        """Whether re-ranking is on and possible (it calls the API)."""
        return self.rerank and self.openai_api_key is not None

    @model_validator(mode="after")
    def _chunk_sizes_are_consistent(self) -> Self:
        if self.chunk_overlap_words >= self.chunk_max_words:
            raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_MAX_WORDS")
        if self.chunk_min_words > self.chunk_max_words:
            raise ValueError("CHUNK_MIN_WORDS must not exceed CHUNK_MAX_WORDS")
        return self

    @model_validator(mode="after")
    def _prices_come_in_pairs(self) -> Self:
        if (self.openai_price_input is None) != (self.openai_price_output is None):
            raise ValueError("set both OPENAI_PRICE_INPUT and OPENAI_PRICE_OUTPUT, or neither")
        if self.max_run_cost_usd is not None and self.openai_price_input is None:
            raise ValueError("MAX_RUN_COST_USD needs OPENAI_PRICE_INPUT and OPENAI_PRICE_OUTPUT")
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
