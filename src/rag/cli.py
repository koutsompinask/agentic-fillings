"""The `rag` command.

  uv run rag index                 chunk the dataset and (re)build the index
  uv run rag search "question"     show retrieved chunks, no LLM call
  uv run rag ask "question"        retrieve, then generate a cited answer

Evaluation is development tooling and lives outside this package: see evals/.
"""

import argparse
from collections.abc import Callable, Sequence

from openai import OpenAIError

from rag import chunking, generate, store
from rag.config import Settings, load_settings_or_exit
from rag.logging_config import configure_logging

Handler = Callable[[Settings, argparse.Namespace], int]


def cmd_index(settings: Settings, args: argparse.Namespace) -> int:
    es = store.connect(settings.es_url)
    store.recreate_index(es, settings.es_index)
    total = 0
    for doc in chunking.load_documents(settings.dataset_dir):
        chunks = chunking.chunk_document(doc)
        total += store.index_chunks(es, settings.es_index, chunks) if chunks else 0
        note = "" if chunks else "   (no text: unreadable)"
        print(f"{doc.id:<38} {len(chunks):>3} chunks{note}")
    print(f"Indexed {total} chunks into '{settings.es_index}'")
    return 0


def cmd_search(settings: Settings, args: argparse.Namespace) -> int:
    es = store.connect(settings.es_url)
    for hit in store.search(es, settings.es_index, args.question, settings.top_k):
        c = hit.chunk
        print(f"\n--- {c.id}  score {hit.score:.2f}  section: {c.section}\n{c.text[:400]}")
    return 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    es = store.connect(settings.es_url)
    unreadable = chunking.unreadable_titles(chunking.load_documents(settings.dataset_dir))
    hits = store.search(es, settings.es_index, args.question, settings.top_k)
    try:
        ans = generate.answer(
            generate.make_client(settings), settings, args.question, hits, unreadable
        )
    except (RuntimeError, OpenAIError) as exc:
        raise SystemExit(f"Could not generate an answer: {exc}") from None

    print(ans.text, "\n\nSources:")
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
        prog="rag", description="Question answering over a tender pack."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    commands: list[tuple[str, str, Handler, bool]] = [
        ("index", "chunk the dataset and (re)build the search index", cmd_index, False),
        ("search", "show the chunks retrieved for a question (no LLM call)", cmd_search, True),
        ("ask", "retrieve, then generate an answer with citations", cmd_ask, True),
    ]
    for name, help_text, handler, takes_question in commands:
        p = sub.add_parser(name, help=help_text, description=help_text)
        if takes_question:
            p.add_argument("question", help="the question to ask, in quotes")
        p.set_defaults(handler=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit code (0 = success)."""
    args = build_parser().parse_args(argv)  # fail fast on bad usage, before any network call
    configure_logging()
    settings = load_settings_or_exit()
    handler: Handler = args.handler
    return handler(settings, args)
