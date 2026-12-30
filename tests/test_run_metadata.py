import json
from pathlib import Path

import pytest
import yaml

from evals import metadata, runner
from evals.compare import load_hits, load_metadata
from rag.chunking import Chunk
from rag.config import Settings
from tests.fakes import FakeRetriever


def make_dataset(root: Path) -> Path:
    (root / "text").mkdir(parents=True)
    words = " ".join(f"w{i}" for i in range(300))
    (root / "text" / "apple.txt").write_text(f"Heading\n{words}\n", encoding="utf-8")
    docs = [{"id": "apple", "code": "APPLE", "title": "Apple", "file": "apple.htm", "source": "u"}]
    (root / "documents.yaml").write_text(yaml.safe_dump(docs))
    qa = [
        {
            "id": "s001",
            "type": "lookup",
            "question": "w5 w6",
            "answer": "x",
            "sources": ["APPLE"],
            "evidence": ["w5"],
        }
    ]
    (root / "qa.yaml").write_text(yaml.safe_dump(qa))
    return root


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("DATASET_DIR", str(make_dataset(tmp_path / "data")))
    monkeypatch.setenv("CHUNK_MAX_WORDS", "100")
    monkeypatch.setenv("CHUNK_OVERLAP_WORDS", "10")
    monkeypatch.setenv("CHUNK_MIN_WORDS", "20")
    return Settings(_env_file=None)


def index_fully(retriever: FakeRetriever, settings: Settings) -> int:
    from rag import chunking

    for doc in chunking.load_documents(settings.dataset_dir):
        retriever.add(
            chunking.chunk_document(
                doc,
                max_words=settings.chunk_max_words,
                overlap_words=settings.chunk_overlap_words,
                min_words=settings.chunk_min_words,
                carry_headers=settings.chunk_carry_headers,
                carry_units=settings.chunk_carry_units,
            )
        )
    return retriever.count()


def test_expected_chunk_count_follows_the_chunk_settings(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    small = metadata.expected_chunk_count(settings)
    monkeypatch.setenv("CHUNK_MAX_WORDS", "250")
    monkeypatch.setenv("CHUNK_MIN_WORDS", "80")
    assert metadata.expected_chunk_count(Settings(_env_file=None)) < small


def test_matching_counts_give_no_warning_and_different_counts_do() -> None:
    assert metadata.stale_index_warning(10, 10) is None
    warning = metadata.stale_index_warning(4580, 9367)
    assert warning is not None and "4580" in warning and "9367" in warning


def test_metadata_records_the_setup_and_the_dataset_hash(settings: Settings) -> None:
    meta = metadata.run_metadata(settings, live_chunks=4, expected_chunks=4)
    assert meta["retriever"] == "bm25" and meta["top_k"] == 5
    assert meta["chunk"] == {
        "max_words": 100,
        "overlap": 10,
        "min_words": 20,
        "carry_headers": True,
        "carry_units": True,
    }
    assert meta["qa_sha256"] == metadata.file_sha256(settings.dataset_dir / "qa.yaml")
    assert meta["index_matches_settings"] is True
    assert meta["embed_context"] is True
    assert set(meta["git"]) == {"commit", "dirty"}


def test_the_dataset_hash_changes_when_the_questions_change(settings: Settings) -> None:
    qa = settings.dataset_dir / "qa.yaml"
    before = metadata.file_sha256(qa)
    qa.write_text(qa.read_text() + "# edited\n")
    assert metadata.file_sha256(qa) != before


def run_with(
    fake: FakeRetriever,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    split: str = "all",
) -> Path:
    monkeypatch.setattr(runner, "build_retriever", lambda s, b=None: fake)
    monkeypatch.setattr(runner, "PROJECT_DIR", tmp_path)  # results/ goes to the temp dir
    return runner.run(settings, with_answers=False, split=split)


def two_question_dataset(settings: Settings) -> None:
    qa_file = settings.dataset_dir / "qa.yaml"
    first = yaml.safe_load(qa_file.read_text())[0]
    qa_file.write_text(yaml.safe_dump([first, first | {"id": "s002"}]))
    split = {"development": ["s001"], "held_out": ["s002"]}
    (settings.dataset_dir / "split.yaml").write_text(yaml.safe_dump(split))


def test_a_run_covers_only_the_requested_part_and_says_so(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    two_question_dataset(settings)
    fake = FakeRetriever()
    index_fully(fake, settings)

    held_out = run_with(fake, settings, monkeypatch, tmp_path, split="held_out")
    meta = load_metadata(held_out)
    assert set(load_hits(held_out)) == {"s002"}
    assert (meta["split"], meta["questions"]) == ("held_out", 1)
    assert meta["split_sha256"] == metadata.file_sha256(settings.dataset_dir / "split.yaml")

    everything = run_with(fake, settings, monkeypatch, tmp_path)
    assert set(load_hits(everything)) == {"s001", "s002"}
    assert load_metadata(everything)["split_sha256"] is None
    assert held_out.exists()  # a part never displaces the full run


def test_an_unknown_split_is_refused_before_any_search(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = FakeRetriever()
    index_fully(fake, settings)
    with pytest.raises(ValueError, match="unknown split"):
        run_with(fake, settings, monkeypatch, tmp_path, split="dev")


def test_a_run_writes_its_metadata_first_and_the_loaders_cope(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = FakeRetriever()
    index_fully(fake, settings)
    path = run_with(fake, settings, monkeypatch, tmp_path)
    first = json.loads(path.read_text().splitlines()[0])
    assert first["metadata"]["index_matches_settings"] is True
    assert load_metadata(path)["chunk"]["max_words"] == 100
    assert set(load_hits(path)) == {"s001"}  # the metadata line is not a question


def test_a_stale_index_is_flagged_loudly_and_recorded(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeRetriever()
    fake.add([Chunk("apple#0", "apple", "APPLE", "Apple", "", 0, "w5 w6 w7")])  # built elsewhere
    path = run_with(fake, settings, monkeypatch, tmp_path)
    assert "the index holds 1 chunks" in caplog.text
    assert load_metadata(path)["index_matches_settings"] is False
    assert path.parent.name == "stale"  # never mistaken for a valid run


def test_a_question_that_mentions_metadata_is_not_mistaken_for_the_record(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    rows = [{"metadata": {"top_k": 5}}, {"id": "q1", "hit": True, "question": "what metadata?"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert load_hits(path) == {"q1": True}


def test_files_without_metadata_still_load(tmp_path: Path) -> None:
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps({"id": "q1", "hit": False}) + "\n")
    assert load_metadata(path) == {}
    assert load_hits(path) == {"q1": False}
