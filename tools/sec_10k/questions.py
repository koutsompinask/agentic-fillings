"""Draft question-and-answer candidates from random chunks and run automatic gates on them.

This is the optional demo generator. The gates are cheap filters, not judges: on this
dataset they passed 20 questions that a human review rejected, so every candidate still
needs review before it enters a golden set (see data/sec-10k/README.md).
"""

import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.chunking import Chunk, Document, chunk_document

from tools.sec_10k.text import norm, numbers

PROMPT = """You write evaluation questions for a retrieval system over SEC 10-K filings.
Company: {name}. Fiscal period ended: {period}.

From the passage below write {n} questions that the passage alone fully answers.
Rules:
- Each question must name the company and the fiscal year or period, so it is unambiguous
  among many filings.
- Mix kinds: "numeric" (a figure), "table" (a value from a table row), "text" (a fact
  stated in prose).
- "evidence" must be ONE span copied character for character from the passage (a sentence
  or table row, max 40 words).
- The answer must be stated in the passage, not computed.
Return only JSON: [{{"question": str, "answer": str, "evidence": str,
"kind": "numeric"|"table"|"text"}}]

Passage:
{passage}"""

ROUND_TRIP_PROMPT = (
    "Answer using only this passage; be brief.\n\nPassage:\n{passage}\n\nQuestion: {question}"
)


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


Ask = Callable[[str], Reply]  # one prompt in, one reply out: a fake in tests, OpenAI in real runs


def parse_candidates(reply: str) -> list[dict[str, Any]]:
    """Extract the JSON list from a model reply; [] when there is none or it is malformed."""
    match = re.search(r"\[.*\]", reply, re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def eligible_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Chunks with enough words and figures to ask about, split into (tables, prose)."""
    usable = [c for c in chunks if len(c.text.split()) >= 80 and len(numbers(c.text)) >= 3]
    tables = [c for c in usable if c.text.count(" | ") >= 5]
    prose = [c for c in usable if c.text.count(" | ") < 5]
    return tables, prose


def company_aliases(label: str, name: str) -> set[str]:
    return {label, name.split()[0].lower().strip(",.")}


def apply_gates(candidate: dict[str, Any], aliases: set[str], seen: set[str]) -> dict[str, Any]:
    """Add the cheap automatic checks. `seen` collects normalised questions to catch duplicates."""
    evidence = str(candidate.get("evidence", ""))
    question = norm(str(candidate.get("question", "")))
    candidate["g_evidence"] = len(evidence) > 10 and norm(evidence) in norm(candidate["passage"])
    candidate["g_company"] = any(a in question for a in aliases)
    candidate["g_unique"] = question not in seen
    seen.add(question)
    candidate["g_answer_in_passage"] = numbers(str(candidate.get("answer", ""))) <= numbers(
        candidate["passage"]
    )
    return candidate


def round_trip(candidate: dict[str, Any], ask: Ask) -> Reply | None:
    """Show a model only the passage: can it reproduce the answer's numbers?

    Returns None (and sets g_roundtrip to None) when the check does not apply.
    """
    answer_numbers = numbers(str(candidate.get("answer", "")))
    applicable = candidate["g_evidence"] and candidate["g_company"] and answer_numbers
    if not applicable:
        candidate["g_roundtrip"] = None
        return None
    reply = ask(
        ROUND_TRIP_PROMPT.format(passage=candidate["passage"], question=candidate["question"])
    )
    candidate["g_roundtrip"] = answer_numbers <= numbers(reply.text)
    return reply


def passed_all(candidate: dict[str, Any]) -> bool:
    return bool(
        candidate["g_evidence"]
        and candidate["g_company"]
        and candidate["g_unique"]
        and candidate["g_answer_in_passage"]
        and candidate["g_roundtrip"] in (True, None)
    )


def generate(
    manifest: list[dict[str, Any]],
    text_dir: Path,
    ask: Ask,
    per_company: int = 6,
    seed: int = 7,
) -> tuple[list[dict[str, Any]], int, int]:
    """Return (candidates with gate flags, input tokens, output tokens)."""
    rng = random.Random(seed)
    tokens_in = tokens_out = 0
    candidates: list[dict[str, Any]] = []
    for entry in manifest:
        label = entry["company"]
        text = (text_dir / f"{label}.txt").read_text(encoding="utf-8")
        tables, prose = eligible_chunks(
            chunk_document(Document(label, label.upper(), entry["name"], text))
        )
        n_tables = per_company // 2
        picked = rng.sample(tables, n_tables) + rng.sample(prose, per_company - n_tables)
        for chunk in picked:
            prompt = PROMPT.format(
                name=entry["name"], period=entry["report_date"], n=2, passage=chunk.text
            )
            reply = ask(prompt)
            tokens_in += reply.input_tokens
            tokens_out += reply.output_tokens
            for item in parse_candidates(reply.text):
                candidates.append(
                    {"company": label, "chunk_id": chunk.id, "passage": chunk.text, **item}
                )
    aliases = {e["company"]: company_aliases(e["company"], e["name"]) for e in manifest}
    seen: set[str] = set()
    for candidate in candidates:
        apply_gates(candidate, aliases[candidate["company"]], seen)
        check = round_trip(candidate, ask)
        if check:
            tokens_in += check.input_tokens
            tokens_out += check.output_tokens
        candidate["passed_all"] = passed_all(candidate)
    return candidates, tokens_in, tokens_out


def write_candidates(candidates: list[dict[str, Any]], path: Path) -> None:
    path.write_text("\n".join(json.dumps(c) for c in candidates) + "\n", encoding="utf-8")
