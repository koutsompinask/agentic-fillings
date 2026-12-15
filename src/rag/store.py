"""Elasticsearch: create the index, bulk-load chunks, keyword (BM25) search."""

from dataclasses import asdict, dataclass

from elasticsearch import Elasticsearch, helpers

from rag.chunking import Chunk


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk and its BM25 score."""

    chunk: Chunk
    score: float


# "english" analyzer: lowercases, removes stop words, stems ("tenders" -> "tender"),
# so a question's wording does not have to match the document exactly.
MAPPING = {
    "properties": {
        "id": {"type": "keyword"},
        "doc_id": {"type": "keyword"},
        "doc_code": {"type": "keyword"},
        "doc_title": {"type": "text", "analyzer": "english"},
        "section": {"type": "text", "analyzer": "english"},
        "index": {"type": "integer"},
        "text": {"type": "text", "analyzer": "english"},
    }
}


def connect(url: str) -> Elasticsearch:
    return Elasticsearch(url, request_timeout=10, retry_on_timeout=True, max_retries=2)


def recreate_index(es: Elasticsearch, index: str) -> None:
    """Drop and rebuild: indexing takes seconds, so incremental updates are not needed yet."""
    es.indices.delete(index=index, ignore_unavailable=True)
    es.indices.create(index=index, mappings=MAPPING)


def index_chunks(es: Elasticsearch, index: str, chunks: list[Chunk]) -> int:
    actions = ({"_index": index, "_id": c.id, "_source": asdict(c)} for c in chunks)
    ok, _ = helpers.bulk(es, actions, refresh="wait_for")  # searchable once this returns
    return ok


def search(es: Elasticsearch, index: str, question: str, k: int) -> list[SearchHit]:
    """Top-k chunks by BM25 over chunk text, heading and document title.

    Tried boosting the heading (section^2): it hurt. A chunk titled "Route risk assessment"
    outranked the chunk that actually answered a question about risk. Plain weight is best.
    """
    response = es.search(
        index=index,
        size=k,
        query={
            "multi_match": {
                "query": question,
                "fields": ["text", "section", "doc_title"],
                "type": "best_fields",
            }
        },
    )
    return [
        SearchHit(chunk=Chunk(**hit["_source"]), score=hit["_score"])
        for hit in response["hits"]["hits"]
    ]
