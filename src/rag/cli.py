"""The `rag` command.

  uv run rag index                 chunk the dataset and (re)build the index
  uv run rag search "question"     show retrieved chunks, no LLM call
  uv run rag ask "question"        retrieve, then generate a cited answer

Evaluation is development tooling and lives outside this package: see evals/.
"""

import argparse
from collections.abc import Callable, Sequence
from typing import get_args

from openai import OpenAIError

from rag import chunking, generate
from rag.config import RetrieverName, Settings, load_settings_or_exit
from rag.logging_config import configure_logging
from rag.openai_client import make_client
from rag.retrieval import build_retriever

Handler = Callable[[Settings, argparse.Namespace], int]


def cmd_index(settings: Settings, args: argparse.Namespace) -> int:
    retriever = build_retriever(settings)
    retriever.reset()
    total = 0
    for doc in chunking.load_documents(settings.dataset_dir):
        chunks = chunking.chunk_document(
            doc,
            max_words=settings.chunk_max_words,
            overlap_words=settings.chunk_overlap_words,
            min_words=settings.chunk_min_words,
            carry_headers=settings.chunk_carry_headers,
            carry_units=settings.chunk_carry_units,
        )
        total += retriever.add(chunks)
        print(f"{doc.id:<38} {len(chunks):>3} chunks")
    print(f"Indexed {total} chunks with the {retriever.name} retriever")
    return 0


def cmd_search(settings: Settings, args: argparse.Namespace) -> int:
    retriever = build_retriever(settings)
    for hit in retriever.search(args.question, settings.top_k):
        c = hit.chunk
        print(f"\n--- {c.id}  score {hit.score:.2f}  section: {c.section}\n{c.text[:400]}")
    return 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    hits = build_retriever(settings).search(args.question, settings.top_k)
    try:
        ans = generate.answer(make_client(settings), settings, args.question, hits)
    except (RuntimeError, OpenAIError) as exc:
        raise SystemExit(f"Could not generate an answer: {exc}") from None

    print(ans.display, "\n\nSources:")
    for n in ans.cited:
        if 1 <= n <= len(hits):
            c = hits[n - 1].chunk
            print(f"  [{n}] {c.doc_title} > {c.section or '-'}  ({c.id})")
    if ans.invalid_citations:
        print(f"  WARNING: cited passages that do not exist: {ans.invalid_citations}")
    cost = f", ${ans.cost_usd:.5f}" if ans.cost_usd is not None else ""
    print(f"\n{ans.input_tokens} input + {ans.output_tokens} output tokens{cost}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag", description="Question answering with citations over a document set."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--retriever",
        choices=get_args(RetrieverName),
        help="search backend (default: the RETRIEVER setting)",
    )

    commands: list[tuple[str, str, Handler, bool]] = [
        ("index", "chunk the dataset and (re)build the search index", cmd_index, False),
        ("search", "show the chunks retrieved for a question (no LLM call)", cmd_search, True),
        ("ask", "retrieve, then generate an answer with citations", cmd_ask, True),
    ]
    for name, help_text, handler, takes_question in commands:
        p = sub.add_parser(name, help=help_text, description=help_text, parents=[common])
        if takes_question:
            p.add_argument("question", help="the question to ask, in quotes")
        p.set_defaults(handler=handler)
    return parser


def apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """Command-line flags win over environment settings."""
    if args.retriever:
        return settings.model_copy(update={"retriever": args.retriever})
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit code (0 = success)."""
    args = build_parser().parse_args(argv)  # fail fast on bad usage, before any network call
    configure_logging()
    settings = apply_overrides(load_settings_or_exit(), args)
    handler: Handler = args.handler
    return handler(settings, args)
