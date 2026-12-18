"""What every Retriever must do, run against every implementation.

The real backends are integration tests: they need `docker compose up -d --wait` and skip
themselves when a service is not reachable. The vector backend uses a fake embedder (no
API calls). The in-memory `FakeRetriever` runs the same suite, so the fake used in other
tests cannot drift from the contract.
"""

from collections.abc import Iterator

import psycopg
import pytest

from rag.chunking import Chunk
from rag.config import Settings
from rag.retrieval import Retriever
from rag.retrieval.bm25 import Bm25Retriever, connect
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.vector import VectorRetriever
from tests.fakes import FakeEmbedder, FakeRetriever

integration = pytest.mark.integration

TEST_ES_INDEX = "contract-test"
TEST_TABLE = "contract_test"
DIMENSIONS = 64


def chunk(n: int, text: str, section: str = "Heading") -> Chunk:
    return Chunk(f"doc#{n}", "doc", "DOC", "A Document", section, n, text)


CHUNKS = [
    chunk(0, "The annual report is filed with the regulator in February."),
    chunk(1, "Product liability insurance of twelve million dollars is required."),
    chunk(2, "The company opens new stores at Easter and on bank holiday weekends."),
]


def _elasticsearch() -> Retriever:
    settings = Settings(_env_file=None)
    es = connect(settings.es_url)
    if not es.ping():
        pytest.skip("Elasticsearch is not running (docker compose up -d --wait)")
    return Bm25Retriever(es, TEST_ES_INDEX)


def _pgvector() -> Retriever:
    settings = Settings(_env_file=None)
    dsn = settings.database_url.get_secret_value()
    try:
        psycopg.connect(dsn, connect_timeout=3).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (docker compose up -d --wait)")
    return VectorRetriever(dsn, FakeEmbedder(DIMENSIONS), TEST_TABLE, DIMENSIONS)


def _hybrid() -> Retriever:
    return HybridRetriever(_elasticsearch(), _pgvector())


@pytest.fixture(
    params=[
        pytest.param(FakeRetriever, id="fake"),
        pytest.param(_elasticsearch, id="bm25", marks=integration),
        pytest.param(_pgvector, id="vector", marks=integration),
        pytest.param(_hybrid, id="hybrid", marks=integration),
    ]
)
def retriever(request: pytest.FixtureRequest) -> Iterator[Retriever]:
    r: Retriever = request.param()
    r.reset()
    yield r
    r.reset()


def test_add_reports_how_many_chunks_it_stored(retriever: Retriever) -> None:
    assert retriever.add(CHUNKS) == 3


def test_most_relevant_chunk_comes_first(retriever: Retriever) -> None:
    retriever.add(CHUNKS)
    hits = retriever.search("when is the annual report filed", k=3)
    assert hits[0].chunk.id == "doc#0"


def test_scores_are_higher_is_better_and_sorted(retriever: Retriever) -> None:
    retriever.add(CHUNKS)
    scores = [h.score for h in retriever.search("insurance for product liability", k=3)]
    assert scores == sorted(scores, reverse=True)


def test_search_returns_at_most_k_hits(retriever: Retriever) -> None:
    retriever.add(CHUNKS)
    assert len(retriever.search("store annual insurance", k=2)) <= 2


def test_stored_chunk_comes_back_unchanged(retriever: Retriever) -> None:
    retriever.add(CHUNKS)
    top = retriever.search("company opens new stores at Easter", k=1)[0].chunk
    assert top == CHUNKS[2]


def test_adding_the_same_chunk_twice_does_not_duplicate_it(retriever: Retriever) -> None:
    retriever.add(CHUNKS)
    retriever.add([CHUNKS[0]])
    ids = [h.chunk.id for h in retriever.search("annual report filed", k=10)]
    assert ids.count("doc#0") == 1


def test_reset_empties_the_index(retriever: Retriever) -> None:
    retriever.add(CHUNKS)
    retriever.reset()
    assert retriever.search("annual report", k=5) == []


def test_count_follows_adds_replacements_and_reset(retriever: Retriever) -> None:
    assert retriever.count() == 0
    retriever.add(CHUNKS)
    assert retriever.count() == 3
    retriever.add([CHUNKS[0]])  # same id again replaces, it does not grow
    assert retriever.count() == 3
    retriever.reset()
    assert retriever.count() == 0
