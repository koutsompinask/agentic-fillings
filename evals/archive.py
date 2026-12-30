"""Keep `results/` down to the latest run of each configuration.

A configuration is what the folder name says: retriever, chunk settings and top-k, plus model
and prompt version for runs that generated answers. When a
run finishes, earlier runs of the same configuration move to
`results/archive/<retriever>/w<max>-o<overlap>-m<min>-k<top_k>/`, so runs you would compare
stay side by side in `results/`. A run whose index did not match its settings is mislabelled
by definition: it goes to `results/archive/stale/` and displaces nothing.

Files are only ever moved, never deleted or overwritten.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.compare import load_metadata

ARCHIVE = "archive"
STALE = "stale"


def config_folder(metadata: dict[str, Any]) -> Path:
    chunk = metadata["chunk"]
    name = f"w{chunk['max_words']}-o{chunk['overlap']}-m{chunk['min_words']}-k{metadata['top_k']}"
    if chunk.get("carry_headers"):  # the chunk texts differ, so the results do too
        name += "-hdr"
    if chunk.get("carry_units"):
        name += "-unit"
    if metadata.get("rerank"):  # a paid step that changes the ranking
        name += "-rerank"
    if metadata.get("per_company_search"):  # the ranking is built differently
        name += "-pc"
    if metadata.get("embed_context"):  # the vectors differ, so the results do too
        name += "-ctx"
    split = metadata.get("split", "all")
    if split != "all":  # a part of the set is not comparable with the whole, or with the other part
        name += f"-split-{split}"
    if metadata.get("ids"):  # a hand-picked list of questions is its own configuration
        name += "-subset"
    generation = metadata.get("generation")
    if generation:  # paid answer runs are their own configuration: a free run never hides them
        name += f"-answers-{generation['model']}-{generation['prompt_version']}"
        if generation.get("calculator"):  # a different tool set gives different answers
            name += "-calc"
    return Path(str(metadata["retriever"])) / name


def _move_run(jsonl: Path, target_dir: Path) -> Path:
    """Move a run's .jsonl and its .md together; refuse to overwrite either."""
    pairs = [(p, target_dir / p.name) for p in (jsonl, jsonl.with_suffix(".md")) if p.exists()]
    taken = [str(target) for _, target in pairs if target.exists()]
    if taken:
        raise FileExistsError(f"not overwriting archived results: {', '.join(taken)}")
    target_dir.mkdir(parents=True, exist_ok=True)
    for source, target in pairs:
        source.rename(target)
    return target_dir / jsonl.name


def archive_previous(
    results_dir: Path,
    new_run: Path,
    pattern: str = "eval-*.jsonl",
    folder_of: Callable[[dict[str, Any]], Path] = config_folder,
) -> Path:
    """Apply the retention rule after `new_run` was written. Returns where `new_run` now is.

    `pattern` picks which files in `results_dir` are runs, and `folder_of` names the
    configuration of one from its metadata (the judge reports have their own).
    """
    new = load_metadata(new_run)
    if new.get("index_matches_settings") is False:
        return _move_run(new_run, results_dir / ARCHIVE / STALE)
    folder = folder_of(new)
    for old in sorted(results_dir.glob(pattern)):
        if old == new_run:
            continue
        metadata = load_metadata(old)
        if metadata and folder_of(metadata) == folder:  # files without metadata stay put
            _move_run(old, results_dir / ARCHIVE / folder)
    return new_run
