import hashlib

import pytest

from rag.config import Settings
from rag.prompts import load_prompt

# A version that has produced results must not change. Editing it fails this test: add v2.
FROZEN = {"v1": "9944abee6c346164bd09b0651caddbab1cb1b96d520fc2c9233cbc9f4fa3cda7"}


@pytest.mark.parametrize("version", sorted(FROZEN))
def test_published_prompt_versions_are_not_edited(version: str) -> None:
    assert load_prompt("answer", version).sha256 == FROZEN[version]


def test_hash_is_of_the_file_content() -> None:
    prompt = load_prompt("answer", "v1")
    assert prompt.sha256 == hashlib.sha256(prompt.text.encode()).hexdigest()


def test_unknown_version_is_an_error() -> None:
    with pytest.raises(FileNotFoundError, match="answer_v99.md"):
        load_prompt("answer", "v99")


def test_settings_reject_a_prompt_version_that_does_not_exist() -> None:
    with pytest.raises(ValueError, match="answer_v99"):
        Settings(_env_file=None, answer_prompt_version="v99")
