"""Run the evaluation:

uv run python -m evals              retrieval metrics only (free, no API key)
uv run python -m evals --answers    also generate answers (costs tokens)
uv run python -m evals --split development   only the questions to tune on (or held_out)
"""

import argparse
from collections.abc import Sequence
from typing import get_args

from evals import runner
from evals.split import SPLITS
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
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default="all",
        help="part of the golden set: tune on `development`, check a finished change on "
        "`held_out`, `all` for the full set (default; see evals/split.py)",
    )
    parser.add_argument(
        "--ids", help="only these question ids, comma-separated (for a paid answer run on a few)"
    )
    args = parser.parse_args(argv)

    configure_logging()
    settings = load_settings_or_exit()
    if args.retriever:
        settings = settings.model_copy(update={"retriever": args.retriever})
    ids = [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None
    path = runner.run(settings, with_answers=args.answers, split=args.split, ids=ids)
    print(f"Results: {path} (and .md for reading)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
