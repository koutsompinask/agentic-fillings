"""Test doubles: deterministic, no network, no services."""

import hashlib
import math
import re
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

from rag.chunking import Chunk
from rag.generate import CitedAnswer
from rag.retrieval import SearchHit


class FakeEmbedder:
    """Hashes words into a fixed-size vector (a bag of words, L2-normalised).

    Texts sharing words get a high cosine similarity, so a vector store can be tested for
    "the closest chunk comes first" without calling any API.
    """

    def __init__(self, dimensions: int = 64, model: str = "fake-embedder") -> None:
        self.dimensions = dimensions
        self.model = model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]


class FakeRetriever:
    """In-memory retriever ranking by shared words. Records what was added."""

    name = "fake"

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.reset_calls = 0

    def reset(self) -> None:
        self.chunks.clear()
        self.reset_calls += 1

    def add(self, chunks: Sequence[Chunk]) -> int:
        for c in chunks:
            self.chunks[c.id] = c
        return len(chunks)

    def count(self) -> int:
        return len(self.chunks)

    def search(self, question: str, k: int) -> list[SearchHit]:
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        scored = [
            SearchHit(c, float(len(words & set(re.findall(r"[a-z0-9]+", c.text.lower())))))
            for c in self.chunks.values()
        ]
        return sorted(scored, key=lambda h: -h.score)[:k]


class FakeResponsesClient:
    """Mimics `client.responses.parse` and records the keyword arguments of every call.

    Used as a fake (it returns a canned structured reply) and as a spy (`calls` shows what
    the code under test sent). `reply=None` mimics a response with nothing parsed.
    """

    def __init__(
        self,
        answer: str = "x",
        *,
        answerable: bool = True,
        citations: list[int] | None = None,
        input_tokens: int = 100,
        output_tokens: int = 20,
        usage: bool = True,
        parsed: bool = True,
        reply: BaseModel | None = None,  # any other structured reply, e.g. a judge verdict
    ) -> None:
        self._reply: BaseModel | None = None
        if parsed:
            self._reply = reply or CitedAnswer(
                answerable=answerable, answer=answer, citations=citations or []
            )
        self._usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
        self._has_usage = usage
        self.calls: list[dict[str, Any]] = []
        self.responses = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            output=[], output_parsed=self._reply, usage=self._usage if self._has_usage else None
        )


class FakeFunctionCall:
    """An output item asking for a tool call, as `client.responses.parse` returns it."""

    type = "function_call"

    def __init__(self, arguments: str, name: str = "calculate", call_id: str = "call_1") -> None:
        self.name = name
        self.arguments = arguments
        self.call_id = call_id

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return {
            "type": self.type,
            "name": self.name,
            "arguments": self.arguments,
            "call_id": self.call_id,
            # added by the SDK's parser and rejected by the API when sent back (a real 400)
            "parsed_arguments": None,
            "id": "fc_123",
            "status": "completed",
        }


def reply(
    answer: str = "x",
    *,
    answerable: bool = True,
    citations: list[int] | None = None,
    tool_calls: Sequence[FakeFunctionCall] = (),
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> Any:
    """A response as `client.responses.parse` returns it: a parsed reply, or tool calls."""
    parsed = None
    if not tool_calls:
        parsed = CitedAnswer(answerable=answerable, answer=answer, citations=citations or [])
    return SimpleNamespace(
        output=list(tool_calls),
        output_parsed=parsed,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class ScriptedClient:
    """Answers each `responses.parse` call with the next item of a script: an exception
    instance is raised, anything else is returned. Records the arguments of every call, and
    fails the test loudly if the code calls more often than the script allows."""

    def __init__(self, *script: Any) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.responses = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._script:
            raise AssertionError("more model calls than the script allows")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
