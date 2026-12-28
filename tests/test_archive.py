import json
from pathlib import Path
from typing import Any

import pytest

from evals.archive import archive_previous, config_folder


def meta(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "retriever": "bm25",
        "top_k": 5,
        "chunk": {"max_words": 250, "overlap": 40, "min_words": 80},
        "index_matches_settings": True,
    }
    return {**base, **overrides}


def write_run(results: Path, stamp: str, metadata: dict[str, Any] | None) -> Path:
    results.mkdir(exist_ok=True)
    jsonl = results / f"eval-{stamp}.jsonl"
    rows: list[dict[str, Any]] = [{"metadata": metadata}] if metadata else []
    rows.append({"id": "s001", "hit": True})
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    jsonl.with_suffix(".md").write_text(stamp)
    return jsonl


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("eval-*"))


def test_folder_is_named_by_retriever_chunking_and_top_k() -> None:
    assert config_folder(meta(retriever="hybrid")) == Path("hybrid/w250-o40-m80-k5")


def test_embedding_context_is_its_own_configuration() -> None:
    assert config_folder(meta(embed_context=False)) == config_folder(meta())
    assert config_folder(meta(embed_context=True)) == Path("bm25/w250-o40-m80-k5-ctx")


def test_a_part_of_the_golden_set_is_its_own_configuration() -> None:
    assert config_folder(meta(split="all")) == config_folder(meta())  # old runs have no split
    assert config_folder(meta(split="held_out")) == Path("bm25/w250-o40-m80-k5-split-held_out")


def test_an_older_run_of_the_same_configuration_is_archived_with_its_markdown(
    tmp_path: Path,
) -> None:
    write_run(tmp_path, "1", meta())
    new = write_run(tmp_path, "2", meta())
    assert archive_previous(tmp_path, new) == new
    assert names(tmp_path) == ["eval-2.jsonl", "eval-2.md"]
    assert names(tmp_path / "archive/bm25/w250-o40-m80-k5") == ["eval-1.jsonl", "eval-1.md"]


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(meta(retriever="vector"), id="retriever"),
        pytest.param(meta(top_k=10), id="top-k"),
        pytest.param(meta(chunk={"max_words": 120, "overlap": 20, "min_words": 40}), id="chunks"),
    ],
)
def test_runs_of_other_configurations_stay(tmp_path: Path, other: dict[str, Any]) -> None:
    write_run(tmp_path, "1", other)
    archive_previous(tmp_path, write_run(tmp_path, "2", meta()))
    assert len(names(tmp_path)) == 4
    assert not (tmp_path / "archive").exists()


def test_a_stale_run_displaces_nothing_and_is_set_aside(tmp_path: Path) -> None:
    write_run(tmp_path, "1", meta())
    stale = write_run(tmp_path, "2", meta(index_matches_settings=False))
    final = archive_previous(tmp_path, stale)
    assert final == tmp_path / "archive/stale/eval-2.jsonl" and final.exists()
    assert names(tmp_path) == ["eval-1.jsonl", "eval-1.md"]


def test_files_without_metadata_are_left_alone(tmp_path: Path) -> None:
    write_run(tmp_path, "0", None)
    archive_previous(tmp_path, write_run(tmp_path, "2", meta()))
    assert "eval-0.jsonl" in names(tmp_path)


def test_an_archived_file_is_never_overwritten(tmp_path: Path) -> None:
    folder = tmp_path / "archive/bm25/w250-o40-m80-k5"
    folder.mkdir(parents=True)
    (folder / "eval-1.md").write_text("earlier")
    old = write_run(tmp_path, "1", meta())
    with pytest.raises(FileExistsError):
        archive_previous(tmp_path, write_run(tmp_path, "2", meta()))
    assert old.exists() and (folder / "eval-1.md").read_text() == "earlier"


def test_a_hand_picked_subset_is_its_own_configuration() -> None:
    assert config_folder(meta(ids=None)) == config_folder(meta())
    assert config_folder(meta(ids=["h216"])) == Path("bm25/w250-o40-m80-k5-subset")


def test_carried_headers_are_their_own_configuration() -> None:
    plain = meta()
    carried = meta(chunk={**plain["chunk"], "carry_headers": True})
    assert config_folder(carried) == Path("bm25/w250-o40-m80-k5-hdr")


def test_per_company_search_is_its_own_configuration() -> None:
    assert config_folder(meta(per_company_search=False)) == config_folder(meta())
    assert config_folder(meta(per_company_search=True)) == Path("bm25/w250-o40-m80-k5-pc")


def test_a_reranked_run_is_its_own_configuration() -> None:
    assert config_folder(meta(rerank=None)) == config_folder(meta())
    assert config_folder(meta(rerank={"model": "m"})) == Path("bm25/w250-o40-m80-k5-rerank")
