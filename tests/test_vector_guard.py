"""The vector table remembers which embedding model filled it, and refuses a different one."""

import psycopg
import pytest

from rag.chunking import Chunk
from rag.config import Settings
from rag.retrieval.vector import VectorRetriever
from tests.fakes import FakeEmbedder

TABLE = "guard_test"
DIMENSIONS = 64
CHUNKS = [Chunk("d#0", "d", "D", "Doc", "S", 0, "The annual report is filed in February.")]

pytestmark = pytest.mark.integration


def retriever(model: str) -> VectorRetriever:
    dsn = Settings(_env_file=None).database_url.get_secret_value()
    try:
        psycopg.connect(dsn, connect_timeout=3).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (docker compose up -d --wait)")
    return VectorRetriever(dsn, FakeEmbedder(DIMENSIONS, model), TABLE, DIMENSIONS)


def test_a_query_with_another_model_is_refused() -> None:
    retriever("model-a").reset()
    retriever("model-a").add(CHUNKS)
    assert retriever("model-a").search("annual report", k=1)  # same model: fine
    with pytest.raises(RuntimeError, match="built with model-a but queries use model-b"):
        retriever("model-b").search("annual report", k=1)
    retriever("model-a").reset()


def test_adding_with_another_model_is_refused_too() -> None:
    retriever("model-a").reset()
    with pytest.raises(RuntimeError, match="rag index"):
        retriever("model-b").add(CHUNKS)
    retriever("model-a").reset()


def test_reset_with_a_new_model_starts_a_new_index() -> None:
    retriever("model-a").reset()
    retriever("model-b").reset()  # re-indexing with another model is the way out
    retriever("model-b").add(CHUNKS)
    assert retriever("model-b").count() == 1
    retriever("model-a").reset()


def test_a_table_without_a_recorded_model_is_accepted() -> None:
    """Tables built before the guard existed carry no comment."""
    retriever("model-a").reset()
    dsn = Settings(_env_file=None).database_url.get_secret_value()
    with psycopg.connect(dsn) as conn:
        conn.execute(f"COMMENT ON TABLE {TABLE} IS NULL")
    retriever("model-b").check_model()
    retriever("model-a").reset()
