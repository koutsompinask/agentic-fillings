"""Run the evaluation:

uv run python -m evals              retrieval metrics only (free, no API key)
uv run python -m evals --answers    also generate answers (costs tokens)
"""

import argparse
from collections.abc import Sequence

from evals import runner
from rag import chunking, store
from rag.config import load_settings_or_exit
from rag.logging_config import configure_logging


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals")
    parser.add_argument(
        "--answers", action="store_true", help="also generate answers (costs tokens)"
    )
    args = parser.parse_args(argv)

    configure_logging()
    settings = load_settings_or_exit()
    es = store.connect(settings.es_url)
    unreadable = chunking.unreadable_titles(chunking.load_documents(settings.dataset_dir))
    path = runner.run(es, settings, unreadable, with_answers=args.answers)
    print(f"Results: {path} (and .md for reading)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
