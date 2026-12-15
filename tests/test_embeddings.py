"""OpenAIEmbedder against a fake client: no network, no cost."""

from types import SimpleNamespace
from typing import Any

import pytest

from rag.embeddings import OpenAIEmbedder


class FakeEmbeddingsClient:
    """Mimics `client.embeddings.create`. Vector i is [float(len(text)), 0, ...]."""

    def __init__(self, dimensions: int = 3, shuffle: bool = False, drop_last: bool = False) -> None:
        self.dimensions = dimensions
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.batches: list[list[str]] = []
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, *, model: str, input: list[str], dimensions: int) -> Any:
        self.batches.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))] + [0.0] * (self.dimensions - 1))
            for i, t in enumerate(input)
        ]
        if self.drop_last:
            data = data[:-1]
        if self.shuffle:
            data.reverse()
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=len(input)))


def embedder(client: FakeEmbeddingsClient, dimensions: int = 3) -> OpenAIEmbedder:
    return OpenAIEmbedder(client, "m", dimensions)  # type: ignore[arg-type]


def test_returns_one_vector_per_text_in_input_order() -> None:
    vectors = embedder(FakeEmbeddingsClient()).embed(["a", "bbb", "cc"])
    assert [v[0] for v in vectors] == [1.0, 3.0, 2.0]


def test_restores_order_when_the_api_returns_items_shuffled() -> None:
    vectors = embedder(FakeEmbeddingsClient(shuffle=True)).embed(["a", "bbb", "cc"])
    assert [v[0] for v in vectors] == [1.0, 3.0, 2.0]


def test_splits_large_inputs_into_batches() -> None:
    client = FakeEmbeddingsClient()
    texts = [f"t{i}" for i in range(OpenAIEmbedder.BATCH_SIZE * 2 + 1)]
    assert len(embedder(client).embed(texts)) == len(texts)
    assert [len(b) for b in client.batches] == [100, 100, 1]


def test_no_texts_means_no_request() -> None:
    client = FakeEmbeddingsClient()
    assert embedder(client).embed([]) == []
    assert client.batches == []


def test_rejects_empty_text_before_calling_the_api() -> None:
    client = FakeEmbeddingsClient()
    with pytest.raises(ValueError, match="empty"):
        embedder(client).embed(["fine", "   "])
    assert client.batches == []


def test_fails_loudly_when_the_api_drops_an_item() -> None:
    with pytest.raises(RuntimeError, match="asked for 2"):
        embedder(FakeEmbeddingsClient(drop_last=True)).embed(["a", "b"])


def test_fails_loudly_on_the_wrong_dimension() -> None:
    with pytest.raises(RuntimeError, match="dimensions"):
        embedder(FakeEmbeddingsClient(dimensions=3), dimensions=8).embed(["a"])


def test_logs_the_tokens_used(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="rag.embeddings")
    embedder(FakeEmbeddingsClient()).embed(["a", "b"])
    assert "2 texts" in caplog.text and "2 tokens" in caplog.text
