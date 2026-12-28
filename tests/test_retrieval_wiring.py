"""Factory and command wiring, with no services running."""

import argparse

import pytest

from rag import cli
from rag.chunking import Chunk
from rag.config import Settings
from rag.embeddings import OpenAIEmbedder
from rag.retrieval import Retriever, build_retriever
from rag.retrieval.bm25 import Bm25Retriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.per_company import PerCompanyRetriever
from rag.retrieval.rerank import RerankingRetriever
from rag.retrieval.vector import VectorRetriever
from tests.fakes import FakeRetriever
from tests.markers import requires_dataset


def built(settings: Settings) -> Retriever:
    """The configured retriever, without the wrappers that are on by default."""
    retriever = build_retriever(settings)
    assert isinstance(retriever, PerCompanyRetriever)
    inner = retriever.inner
    return inner.inner if isinstance(inner, RerankingRetriever) else inner


def test_factory_wraps_the_retriever_in_per_company_search_by_default() -> None:
    assert isinstance(build_retriever(Settings(_env_file=None)), PerCompanyRetriever)


def test_reranking_is_on_with_an_api_key_and_skipped_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    without = build_retriever(Settings(_env_file=None))
    assert isinstance(without, PerCompanyRetriever)
    assert not isinstance(without.inner, RerankingRetriever)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    with_key = build_retriever(Settings(_env_file=None))
    assert isinstance(with_key, PerCompanyRetriever)
    assert isinstance(with_key.inner, RerankingRetriever)
    monkeypatch.setenv("RERANK", "false")
    off = build_retriever(Settings(_env_file=None))
    assert isinstance(off, PerCompanyRetriever)
    assert not isinstance(off.inner, RerankingRetriever)


def test_per_company_search_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PER_COMPANY_SEARCH", "false")
    assert isinstance(build_retriever(Settings(_env_file=None)), Bm25Retriever)


def test_factory_builds_bm25_by_default_without_connecting() -> None:
    assert isinstance(built(Settings(_env_file=None)), Bm25Retriever)


def test_factory_builds_the_vector_retriever_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVER", "vector")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    retriever = built(Settings(_env_file=None))
    assert isinstance(retriever, VectorRetriever)  # constructing must not touch the network
    assert isinstance(OpenAIEmbedder(None, "m", 8), OpenAIEmbedder)  # type: ignore[arg-type]


def test_embed_context_is_on_by_default_and_reaches_the_vector_retriever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVER", "vector")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    on = built(Settings(_env_file=None))  # the default
    monkeypatch.setenv("EMBED_CONTEXT", "false")
    off = built(Settings(_env_file=None))
    assert isinstance(off, VectorRetriever) and isinstance(on, VectorRetriever)
    assert (off.embed_context, on.embed_context) == (False, True)


def test_vector_retriever_needs_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVER", "vector")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        build_retriever(Settings(_env_file=None))


def test_command_line_flag_overrides_the_environment_setting() -> None:
    args = cli.build_parser().parse_args(["search", "q", "--retriever", "vector"])
    settings = cli.apply_overrides(Settings(_env_file=None), args)
    assert settings.retriever == "vector"
    plain = cli.build_parser().parse_args(["search", "q"])
    assert cli.apply_overrides(Settings(_env_file=None), plain).retriever == "bm25"


@requires_dataset
def test_index_command_resets_then_adds_every_chunk(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeRetriever()
    monkeypatch.setattr(cli, "build_retriever", lambda settings: fake)
    assert cli.cmd_index(Settings(_env_file=None), argparse.Namespace()) == 0
    assert fake.reset_calls == 1
    assert len(fake.chunks) > 100  # the whole dataset, chunked
    assert "fake retriever" in capsys.readouterr().out


@requires_dataset
def test_index_command_uses_the_configured_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes: dict[str, int] = {}
    for max_words in ("250", "120"):
        fake = FakeRetriever()
        monkeypatch.setattr(cli, "build_retriever", lambda settings, f=fake: f)
        monkeypatch.setenv("CHUNK_MAX_WORDS", max_words)
        monkeypatch.setenv("CHUNK_MIN_WORDS", "40")
        monkeypatch.setenv("CHUNK_CARRY_HEADERS", "false")  # carried lines are added on top of
        monkeypatch.setenv("CHUNK_CARRY_UNITS", "false")  # the size limit; this test is about it
        cli.cmd_index(Settings(_env_file=None), argparse.Namespace())
        sizes[max_words] = len(fake.chunks)
        assert all(len(c.text.split()) <= int(max_words) for c in fake.chunks.values())
    assert sizes["120"] > sizes["250"]  # smaller chunks, more of them


def test_search_command_prints_the_best_chunk(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeRetriever()
    fake.add([Chunk("d#0", "d", "D", "Doc", "Dates", 0, "annual report is filed in January")])
    monkeypatch.setattr(cli, "build_retriever", lambda settings: fake)
    cli.cmd_search(Settings(_env_file=None), argparse.Namespace(question="annual report"))
    assert "d#0" in capsys.readouterr().out


def test_factory_builds_a_hybrid_of_both_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVER", "hybrid")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    assert isinstance(built(Settings(_env_file=None)), HybridRetriever)
