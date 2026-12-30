"""Build the configured retriever from settings."""

import logging

from rag.budget import Budget
from rag.chunking import load_documents
from rag.config import Settings
from rag.embeddings import OpenAIEmbedder
from rag.openai_client import make_client
from rag.retrieval.base import Retriever
from rag.retrieval.bm25 import Bm25Retriever, connect
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.per_company import PerCompanyRetriever
from rag.retrieval.rerank import RerankingRetriever
from rag.retrieval.vector import VectorRetriever

log = logging.getLogger(__name__)


def _bm25(settings: Settings) -> Bm25Retriever:
    return Bm25Retriever(connect(settings.es_url), settings.es_index)


def _vector(settings: Settings) -> VectorRetriever:
    embedder = OpenAIEmbedder(
        make_client(settings), settings.embedding_model, settings.embedding_dimensions
    )
    return VectorRetriever(
        settings.database_url.get_secret_value(),
        embedder,
        settings.vector_table,
        settings.embedding_dimensions,
        embed_context=settings.embed_context,
    )


def build_retriever(settings: Settings, budget: Budget | None = None) -> Retriever:
    """Construction never contacts a service; connections happen on first use."""
    retriever = _build(settings)
    if settings.rerank and not settings.reranking:
        log.warning("RERANK is on but OPENAI_API_KEY is not set: searching without re-ranking")
    if settings.reranking:
        retriever = RerankingRetriever(retriever, make_client(settings), settings, budget)
    if settings.per_company_search:
        # A re-ranker already picks the best k of its candidates, so no overfetching here.
        return PerCompanyRetriever(
            retriever, load_documents(settings.dataset_dir), overfetch=not settings.reranking
        )
    return retriever


def _build(settings: Settings) -> Retriever:
    if settings.retriever == "bm25":
        return _bm25(settings)
    if settings.retriever == "vector":
        return _vector(settings)
    return HybridRetriever(
        _bm25(settings),
        _vector(settings),
        candidates=settings.hybrid_candidates,
        rrf_k=settings.hybrid_rrf_k,
    )
