"""Semantic search over chunk embeddings stored in PostgreSQL with pgvector."""

from collections.abc import Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql

from rag.chunking import Chunk
from rag.embeddings import Embedder
from rag.retrieval.base import SearchHit

_COLUMNS = ("id", "doc_id", "doc_code", "doc_title", "section", "chunk_index", "text")


def embedding_text(chunk: Chunk, with_context: bool) -> str:
    """The text that is embedded for a chunk.

    A chunk's own words often do not say which filing they come from ("Total (1) | 3,940 |
    4,343 ..."), so the vectors of two companies' lease notes look alike. With
    `with_context` the document title and section heading are put in front, which is what BM25
    already indexes. Questions are always embedded as they are. Measured: +19 points of hit@5
    on the development questions (docs/evaluation.md).
    """
    if not with_context:
        return chunk.text
    heading = f"{chunk.doc_title} | {chunk.section}" if chunk.section else chunk.doc_title
    return f"{heading}\n{chunk.text}"


MODEL_TAG = "embedding_model="


class VectorRetriever:
    """Nearest-neighbour search by cosine distance over OpenAI embeddings.

    Chunks and questions must be embedded by the same model: vectors from different models
    live in different spaces, so their distances mean nothing.

    No ANN index (HNSW/IVFFlat): with ~150 rows, an exact scan takes microseconds and is
    exact. An ANN index trades recall for speed and pays off from roughly 100k+ vectors,
    where a full scan becomes the bottleneck. It would also hide retrieval errors in
    evaluation, since results become approximate.

    Connections are opened per operation and never at construction.
    """

    name = "vector"

    def __init__(
        self,
        dsn: str,
        embedder: Embedder,
        table: str,
        dimensions: int,
        embed_context: bool = False,
    ) -> None:
        self.embed_context = embed_context
        self._dsn = dsn
        self._embedder = embedder
        self._table = sql.Identifier(table)  # table names cannot be bound parameters
        self._dimensions = dimensions

    def reset(self) -> None:
        """Drop and recreate the table: indexing takes seconds, no migrations needed."""
        with psycopg.connect(self._dsn) as conn:
            # Also done by db/init.sql; repeated here so the class works on any database
            # where the user may create extensions.
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE {} (
                        id          text PRIMARY KEY,
                        doc_id      text NOT NULL,
                        doc_code    text NOT NULL,
                        doc_title   text NOT NULL,
                        section     text NOT NULL,
                        chunk_index integer NOT NULL,
                        text        text NOT NULL,
                        embedding   vector({}) NOT NULL
                    )
                    """
                ).format(self._table, sql.Literal(self._dimensions))
            )
            # Vectors of different models cannot be compared; record which one filled the table.
            conn.execute(
                sql.SQL("COMMENT ON TABLE {} IS {}").format(
                    self._table, sql.Literal(f"{MODEL_TAG}{self._embedder.model}")
                )
            )

    def add(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        self.check_model()
        # Embed first: if the API fails, nothing has been written.
        vectors = self._embedder.embed([embedding_text(c, self.embed_context) for c in chunks])
        rows = [
            (c.id, c.doc_id, c.doc_code, c.doc_title, c.section, c.index, c.text, Vector(v))
            for c, v in zip(chunks, vectors, strict=True)
        ]
        # Same id twice replaces the row, so indexing is idempotent.
        query = sql.SQL(
            """
            INSERT INTO {table} ({columns}, embedding) VALUES ({placeholders}, %s)
            ON CONFLICT (id) DO UPDATE SET
                {updates}, embedding = EXCLUDED.embedding
            """
        ).format(
            table=self._table,
            columns=sql.SQL(", ").join(map(sql.Identifier, _COLUMNS)),
            placeholders=sql.SQL(", ").join(sql.Placeholder() * len(_COLUMNS)),
            updates=sql.SQL(", ").join(
                sql.SQL("{0} = EXCLUDED.{0}").format(sql.Identifier(c)) for c in _COLUMNS[1:]
            ),
        )
        with self._connect() as conn:  # one transaction: all rows or none
            conn.cursor().executemany(query, rows)
        return len(rows)

    def count(self) -> int:
        query = sql.SQL("SELECT count(*) FROM {table}").format(table=self._table)
        with self._connect() as conn:
            row = conn.execute(query).fetchone()
        return int(row[0]) if row else 0

    def check_model(self) -> None:
        """Refuse to mix embedding models: raise if the table was built with another one.

        A table indexed before this check existed has no recorded model and is accepted.
        """
        query = sql.SQL("SELECT obj_description(to_regclass({}), 'pg_class')").format(
            sql.Literal(self._table.as_string())
        )
        with self._connect() as conn:
            row = conn.execute(query).fetchone()
        comment = row[0] if row else None
        if isinstance(comment, str) and comment.startswith(MODEL_TAG):
            built_with = comment.removeprefix(MODEL_TAG)
            if built_with != self._embedder.model:
                raise RuntimeError(
                    f"the index was built with {built_with} but queries use "
                    f"{self._embedder.model}: run `rag index` again or change EMBEDDING_MODEL"
                )

    def search(self, question: str, k: int) -> list[SearchHit]:
        self.check_model()
        query_vector = Vector(self._embedder.embed([question])[0])
        # `<=>` is cosine distance (0 = same direction, 2 = opposite): smaller is closer.
        query = sql.SQL(
            """
            SELECT {columns}, embedding <=> %s AS distance
            FROM {table}
            ORDER BY distance
            LIMIT %s
            """
        ).format(
            columns=sql.SQL(", ").join(map(sql.Identifier, _COLUMNS)),
            table=self._table,
        )
        with self._connect() as conn:
            rows = conn.execute(query, (query_vector, k)).fetchall()
        return [
            SearchHit(
                chunk=Chunk(
                    id=r[0],
                    doc_id=r[1],
                    doc_code=r[2],
                    doc_title=r[3],
                    section=r[4],
                    index=r[5],
                    text=r[6],
                ),
                score=1.0 - r[7],  # similarity: higher is better, like every retriever
            )
            for r in rows
        ]

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._dsn)
        register_vector(conn)  # teaches psycopg to send and read the `vector` type
        return conn
