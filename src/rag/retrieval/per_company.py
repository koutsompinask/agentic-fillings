"""One search per company for questions that name several companies.

"Which employs more people, Apple or Microsoft?" needs a passage from each filing. One search
for the whole question ranks the chunks that best match all of it, and the second company's
passage often falls out of the top results. Here the question is searched once per company
named in it (with the other companies' names removed), and the results are interleaved, so
the best chunk of each company comes first. Each company gets the usual `k` chunks, so a
question about two companies returns up to 2k (on development, 10 chunks found both facts for
9 of 12 such questions; plain search with the same 10 found 4). At most MAX_COMPANIES count.

Plain code, no model call: the companies are found by matching names from the document
titles. A question naming fewer than two companies goes to the wrapped retriever unchanged.
"""

import re
from collections.abc import Sequence

from rag.chunking import Chunk, Document
from rag.retrieval.base import Retriever, SearchHit

# Words that end a company's legal name and are not part of how people refer to it.
_LEGAL = {"inc", "corp", "corporation", "co", "company", "ltd", "plc"}
_SEPARATOR = r"[\s\-.]*"  # "Coca-Cola", "Coca Cola" and "ExxonMobil" are one name
DEPTH_PER_COMPANY = 20  # chunks asked for per company before keeping the best of its own
MAX_COMPANIES = 4  # more than this is a survey, not a comparison: the prompt would be huge


def company_pattern(title: str) -> re.Pattern[str]:
    """A pattern for the ways a document's company is named: "JPMorgan Chase", "JPMorgan"."""
    name = title.split(" - ")[0].lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", name) if t and t not in _LEGAL]
    if not tokens:
        raise ValueError(f"no company name in the title {title!r}")
    alternatives = [_SEPARATOR.join(re.escape(t) for t in tokens)]
    if len(tokens) > 1 and len(tokens[0]) >= 5:
        alternatives.append(re.escape(tokens[0]))  # "Exxon", "JPMorgan", "Amazon"
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b", re.IGNORECASE)


class PerCompanyRetriever:
    """Wraps a retriever; see the module docstring."""

    def __init__(
        self, inner: Retriever, documents: Sequence[Document], overfetch: bool = True
    ) -> None:
        self._inner = inner
        self._overfetch = overfetch
        self._patterns = {doc.code: company_pattern(doc.title) for doc in documents}
        self.name = inner.name

    @property
    def inner(self) -> Retriever:
        return self._inner

    def reset(self) -> None:
        self._inner.reset()

    def add(self, chunks: Sequence[Chunk]) -> int:
        return self._inner.add(chunks)

    def count(self) -> int:
        return self._inner.count()

    def mentioned(self, question: str) -> list[str]:
        """Codes of the companies the question names, in the order they appear."""
        found = [
            (m.start(), code)
            for code, pattern in self._patterns.items()
            if (m := pattern.search(question))
        ]
        return [code for _, code in sorted(found)]

    def search(self, question: str, k: int) -> list[SearchHit]:
        codes = self.mentioned(question)[:MAX_COMPANIES]
        if len(codes) < 2:
            return self._inner.search(question, k)
        rankings = []
        for code in codes:
            others = [self._patterns[c] for c in codes if c != code]
            narrowed = question
            for pattern in others:
                narrowed = pattern.sub("", narrowed)
            hits = self._inner.search(narrowed, max(DEPTH_PER_COMPANY, k) if self._overfetch else k)
            rankings.append([h for h in hits if h.chunk.doc_code == code])
        merged: list[SearchHit] = []
        for rank in range(max(map(len, rankings))):
            for ranking in rankings:
                if rank < len(ranking) and rank < k:
                    merged.append(ranking[rank])
        return merged
