"""Run the evaluation:

uv run python -m evals              retrieval metrics only (free, no API key)
uv run python -m evals --answers    also generate answers (costs tokens)
"""

import argparse
import logging

from evals import runner
from rag import chunking, store
from rag.config import load_settings_or_exit


def main() -> int:
    parser = argparse.ArgumentParser(prog="evals")
    parser.add_argument(
        "--answers", action="store_true", help="also generate answers (costs tokens)"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("elastic_transport").setLevel(logging.WARNING)
    for noisy in ("httpx", "httpx2", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = load_settings_or_exit()
    es = store.connect(settings.es_url)
    unreadable = chunking.unreadable_titles(chunking.load_documents(settings.dataset_dir))
    path = runner.run(es, settings, unreadable, with_answers=args.answers)
    print(f"Results: {path} (and .md for reading)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
