"""The text of every passage the labelled answers cite, saved next to the labels.

Labels point at chunk ids ("apple#183"). An id only names the same text while the chunker
settings and documents are unchanged, so after any chunking change the labels would silently
refer to other text. `labels_passages.yaml` keeps the text the answers were produced and
labelled with; the judge reads passages from it, not from the chunker.

uv run python -m evals.label_passages     write or refresh the file (free, no API call)

Refresh it only when the labels change, never to follow a new chunker: a labelled answer
was written from the passages it was shown.
"""

import argparse
import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from evals.judge import load_chunks
from rag.chunking import Chunk
from rag.config import DEFAULT_DATASET_DIR, Settings

PASSAGES_FILE = "labels_passages.yaml"
LABEL_FILES = ("labels.yaml", "labels_synthetic.yaml")
HEADER = (
    "# Text of every chunk cited by the labelled answers (labels.yaml, labels_synthetic.yaml),\n"
    "# as chunked when they were produced. Generated: uv run python -m evals.label_passages\n"
    "# Chunks the chunker produces today may differ; these are the ones the labels refer to.\n"
)


def cited_ids(dataset_dir: Path) -> list[str]:
    ids = {
        chunk_id
        for name in LABEL_FILES
        for row in yaml.safe_load((dataset_dir / name).read_text(encoding="utf-8"))
        for chunk_id in row["cited_chunks"]
    }
    return sorted(ids)


def load_passages(dataset_dir: Path) -> dict[str, Chunk]:
    """The saved passages by chunk id."""
    raw: dict[str, dict[str, Any]] = yaml.safe_load(
        (dataset_dir / PASSAGES_FILE).read_text(encoding="utf-8")
    )
    return {chunk_id: Chunk(**fields) for chunk_id, fields in raw.items()}


def write_passages(settings: Settings) -> Path:
    chunks = load_chunks(settings)
    missing = [i for i in cited_ids(settings.dataset_dir) if i not in chunks]
    if missing:
        raise SystemExit(
            f"not produced by the current chunker: {', '.join(missing)}. The labels were made "
            "with other chunk settings: restore them (CHUNK_MAX_WORDS etc.) and retry."
        )
    data = {
        i: {k: v for k, v in dataclasses.asdict(chunks[i]).items() if k != "id"} | {"id": i}
        for i in cited_ids(settings.dataset_dir)
    }
    path = settings.dataset_dir / PASSAGES_FILE
    path.write_text(
        HEADER + yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(prog="evals.label_passages", description=__doc__).parse_args(argv)
    path = write_passages(Settings())
    print(f"Wrote {path} ({len(cited_ids(DEFAULT_DATASET_DIR))} passages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
