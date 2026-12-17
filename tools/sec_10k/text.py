"""Shared text helpers for the dataset tools."""

import re

_SPACES = re.compile(r"\s+")
_NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def norm(text: str) -> str:
    """Whitespace- and case-insensitive form, used to compare evidence with source text."""
    return _SPACES.sub(" ", text).lower().strip()


def numbers(text: str) -> set[str]:
    """Numeric tokens without thousands separators: "1,234.5" -> "1234.5"."""
    return {n.replace(",", "") for n in _NUMBER.findall(text)}
