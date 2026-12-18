"""The label files must stay well formed: the judge is measured against them."""

from typing import Any

import yaml

from rag.config import DEFAULT_DATASET_DIR


def test_labels_are_well_formed_and_refer_to_golden_questions() -> None:
    labels = yaml.safe_load((DEFAULT_DATASET_DIR / "labels.yaml").read_text(encoding="utf-8"))
    qa = yaml.safe_load((DEFAULT_DATASET_DIR / "qa.yaml").read_text(encoding="utf-8"))
    ids = [row["id"] for row in labels]
    assert len(ids) == len(set(ids))
    assert set(ids) <= {q["id"] for q in qa}
    for row in labels:
        assert row["correct"] in {"yes", "no"}, row["id"]
        assert row["grounded"] in {"yes", "no", "na"}, row["id"]
        assert row["failure"] in {"none", "retrieval", "generation", "golden_set"}, row["id"]
        assert (row["failure"] == "none") == (row["correct"] == "yes"), row["id"]
        assert (row["grounded"] == "na") == (not row["model_answerable"]), row["id"]


def test_synthetic_rows_are_wrong_in_the_way_they_claim() -> None:
    def load(name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = yaml.safe_load(
            (DEFAULT_DATASET_DIR / name).read_text(encoding="utf-8")
        )
        return rows

    real = {row["id"]: row for row in load("labels.yaml")}
    synthetic = load("labels_synthetic.yaml")
    assert len({row["id"] for row in synthetic}) == len(synthetic)
    for row in synthetic:
        base = real[row["base_id"]]
        assert base["correct"] == "yes", row["id"]  # perturbed from a right answer
        assert row["grounded"] == "no", row["id"]
        if row["perturbation"] == "wrong_citation":
            assert row["correct"] == "yes" and row["model_answer"] == base["model_answer"]
            assert not set(row["cited_chunks"]) & set(base["cited_chunks"]), row["id"]
        else:
            assert row["correct"] == "no" and row["model_answer"] != base["model_answer"]
