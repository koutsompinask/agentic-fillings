"""Keyword search (BM25) with Elasticsearch."""

from collections.abc import Sequence
from dataclasses import asdict

from elasticsearch import Elasticsearch, helpers

from rag.chunking import Chunk
from rag.retrieval.base import SearchHit

# "english" analyzer: lowercases, removes stop words, stems ("reports" -> "report"),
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


class Bm25Retriever:
    name = "bm25"

    def __init__(self, es: Elasticsearch, index: str) -> None:
        self._es = es
        self._index = index

    def reset(self) -> None:
        """Drop and rebuild: indexing takes seconds, so incremental updates are not needed."""
        self._es.indices.delete(index=self._index, ignore_unavailable=True)
        self._es.indices.create(index=self._index, mappings=MAPPING)

    def add(self, chunks: Sequence[Chunk]) -> int:
        # _id = chunk id, so adding the same chunk twice replaces it.
        actions = ({"_index": self._index, "_id": c.id, "_source": asdict(c)} for c in chunks)
        ok, _ = helpers.bulk(self._es, actions, refresh="wait_for")  # searchable on return
        return ok

    def count(self) -> int:
        return int(self._es.count(index=self._index)["count"])

    def search(self, question: str, k: int) -> list[SearchHit]:
        """Top-k chunks by BM25 over chunk text, heading and document title.

        Tried boosting the heading (section^2): it hurt. A chunk titled "Route risk
        assessment" outranked the chunk that actually answered a question about risk.
        """
        response = self._es.search(
            index=self._index,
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
