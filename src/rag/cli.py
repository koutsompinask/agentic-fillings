"""CLI.

  uv run rag index                 chunk the dataset and (re)build the index
  uv run rag search "question"     show retrieved chunks, no LLM call
  uv run rag ask "question"        retrieve + generate a cited answer

Evaluation is development tooling and lives outside this package: see evals/.
"""

import argparse
import logging
import sys

from openai import OpenAIError

from rag import chunking, store
from rag.config import load_settings_or_exit


def main() -> int:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index")
    for name in ("search", "ask"):
        p = sub.add_parser(name)
        p.add_argument("question")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("elastic_transport").setLevel(logging.WARNING)
    for noisy in ("httpx", "httpx2", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = load_settings_or_exit()
    es = store.connect(settings.es_url)
    docs = chunking.load_documents(settings.dataset_dir)
    unreadable = chunking.unreadable_titles(docs)

    if args.command == "index":
        store.recreate_index(es, settings.es_index)
        total = 0
        for doc in docs:
            chunks = chunking.chunk_document(doc)
            total += store.index_chunks(es, settings.es_index, chunks) if chunks else 0
            note = "" if chunks else "   (no text: unreadable)"
            print(f"{doc.id:<38} {len(chunks):>3} chunks{note}")
        print(f"Indexed {total} chunks into '{settings.es_index}'")

    elif args.command == "search":
        for hit in store.search(es, settings.es_index, args.question, settings.top_k):
            c = hit.chunk
            print(f"\n--- {c.id}  score {hit.score:.2f}  section: {c.section}\n{c.text[:400]}")

    elif args.command == "ask":
        from rag import generate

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


if __name__ == "__main__":
    sys.exit(main())
