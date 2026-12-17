"""Command line: python -m tools.sec_10k {fetch,extract,generate,build} [--dataset DIR]."""

import argparse
import json
from pathlib import Path

from rag.config import DEFAULT_DATASET_DIR, load_settings_or_exit
from rag.openai_client import make_client

from tools.sec_10k import dataset, edgar, extract, questions


def _openai_ask() -> questions.Ask:
    settings = load_settings_or_exit()
    client = make_client(settings)

    def ask(prompt: str) -> questions.Reply:
        response = client.responses.create(model=settings.openai_model, input=prompt, store=False)
        usage = response.usage
        return questions.Reply(
            response.output_text,
            usage.input_tokens if usage else 0,
            usage.output_tokens if usage else 0,
        )

    return ask


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.sec_10k", description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download the latest 10-K of each company (needs SEC_USER_AGENT)")
    sub.add_parser("extract", help="turn the downloaded HTML into text/*.txt")
    gen = sub.add_parser("generate", help="draft candidate questions with the LLM (paid)")
    gen.add_argument("--per-company", type=int, default=6)
    gen.add_argument(
        "--output",
        type=Path,
        required=True,  # no default: candidates.jsonl is what review.yaml's indices refer to
        help="where to write the candidates (never overwrite a reviewed candidates.jsonl)",
    )
    sub.add_parser("build", help="assemble and verify qa.yaml and documents.yaml")
    args = parser.parse_args()

    root: Path = args.dataset
    if args.command == "fetch":
        edgar.fetch_all(root / "raw", root / "manifest.json")
    elif args.command == "extract":
        extract.extract_all(root / "raw", root / "text")
    elif args.command == "generate":
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        found, tokens_in, tokens_out = questions.generate(
            manifest, root / "text", _openai_ask(), per_company=args.per_company
        )
        questions.write_candidates(found, args.output)
        passed = sum(1 for c in found if c["passed_all"])
        print(
            f"{len(found)} candidates, {passed} passed every gate; "
            f"tokens {tokens_in:,} in, {tokens_out:,} out"
        )
    else:
        dataset.build(root)


if __name__ == "__main__":
    main()
