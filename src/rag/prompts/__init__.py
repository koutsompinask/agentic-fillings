"""Prompts live in versioned files, `<name>_<version>.md`.

A prompt is part of an experiment's setup: never edit a version that has produced results,
add the next one. The hash recorded with every run catches an edit made anyway.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str
    sha256: str


def load_prompt(name: str, version: str) -> Prompt:
    path = PROMPT_DIR / f"{name}_{version}.md"
    if not path.is_file():
        raise FileNotFoundError(f"no prompt {path.name} in {PROMPT_DIR}")
    text = path.read_text(encoding="utf-8")
    return Prompt(name, version, text, hashlib.sha256(text.encode()).hexdigest())
