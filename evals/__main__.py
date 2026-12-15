"""Run the evaluation:

uv run python -m evals              retrieval metrics only (free, no API key)
uv run python -m evals --answers    also generate answers (costs tokens)
"""

import argparse
from collections.abc import Sequence
from typing import get_args

from evals import runner
from rag.config import RetrieverName, load_settings_or_exit
from rag.logging_config import configure_logging


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals")
    parser.add_argument(
        "--retriever", choices=get_args(RetrieverName), help="search backend (default: RETRIEVER)"
    )
    parser.add_argument(
        "--answers", action="store_true", help="also generate answers (costs tokens)"
    )
    args = parser.parse_args(argv)

    configure_logging()
    settings = load_settings_or_exit()
    if args.retriever:
        settings = settings.model_copy(update={"retriever": args.retriever})
    path = runner.run(settings, with_answers=args.answers)
    print(f"Results: {path} (and .md for reading)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
