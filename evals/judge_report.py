"""Run the LLM judge and report on it (costs tokens):

uv run python -m evals.judge_report labels                     can we trust the judge?
uv run python -m evals.judge_report run results/eval-....jsonl how good is the app?

`labels` compares the judge with the labelled answers. Real rows (labels.yaml) and synthetic
ones (labels_synthetic.yaml, wrong on purpose) are reported separately: almost every real
answer is good, so agreement on them alone says little about whether the judge can spot a
bad one.

`run` judges every answer of one `evals --answers` run. Refusals are settled by code: right
for an unanswerable question, wrong otherwise. An answer to an unanswerable question is wrong
whatever the judge thinks of its grounding. A wrong answer is put down to retrieval when the
evidence was not retrieved, else to generation; read those rows before trusting it, the
golden set can be wrong too.

Both write a .jsonl and a readable .md to results/judge/, which keeps the latest report of
each configuration and archives earlier ones, like results/ does for eval runs.
"""

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI, OpenAIError

from evals import archive
from evals.checks import UNANSWERABLE
from evals.compare import load_metadata
from evals.judge import JudgeError, Verdict, judge, load_chunks
from evals.label_passages import load_passages
from evals.metadata import file_sha256, git_state
from rag.budget import Budget, BudgetExceeded
from rag.chunking import Chunk
from rag.config import PROJECT_DIR, Settings, load_settings_or_exit
from rag.logging_config import configure_logging
from rag.openai_client import make_client
from rag.prompts import load_prompt

log = logging.getLogger(__name__)

LABEL_FILES = {"real": "labels.yaml", "synthetic": "labels_synthetic.yaml"}
VERDICTS = ("correct", "grounded")


def load_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    """The labelled answers (refusals are not judged), each tagged with its set."""
    return [
        row | {"set": name}
        for name, filename in LABEL_FILES.items()
        for row in yaml.safe_load((dataset_dir / filename).read_text(encoding="utf-8"))
        if row["model_answerable"]
    ]


def run_metadata(settings: Settings) -> dict[str, Any]:
    prompt = load_prompt("judge", settings.judge_prompt_version)
    schema = json.dumps(Verdict.model_json_schema(), sort_keys=True)
    return {
        "judge_model": settings.judge_model,
        "prompt_version": prompt.version,
        "prompt_sha256": prompt.sha256,
        "schema_sha256": hashlib.sha256(schema.encode()).hexdigest(),
        "labels_sha256": {
            name: file_sha256(settings.dataset_dir / f) for name, f in LABEL_FILES.items()
        },
        "chunk": {
            "max_words": settings.chunk_max_words,
            "overlap": settings.chunk_overlap_words,
            "min_words": settings.chunk_min_words,
            "carry_headers": settings.chunk_carry_headers,
            "carry_units": settings.chunk_carry_units,
        },
        "git": git_state(),
    }


def try_judge(
    client: OpenAI,
    settings: Settings,
    row: Mapping[str, Any],
    chunks: Mapping[str, Chunk],
    budget: Budget | None = None,
) -> dict[str, Any]:
    """The judge's verdict and usage, or `error`. A failed call is recorded, not raised: the
    verdicts already paid for must not be lost."""
    try:
        done = judge(client, settings, row, chunks, budget)
    except (JudgeError, OpenAIError) as error:
        log.error("%s: not judged: %s", row["id"], error)
        return {"error": f"{type(error).__name__}: {error}"}
    log.info("%s judged", row["id"])
    return {
        "verdict": done.verdict.model_dump(),
        "input_tokens": done.input_tokens,
        "output_tokens": done.output_tokens,
        "cost_usd": done.cost_usd,
    }


def judge_labels(client: OpenAI, settings: Settings) -> list[dict[str, Any]]:
    chunks = load_passages(settings.dataset_dir)  # as labelled, whatever the chunker does now
    return [
        {
            "id": row["id"],
            "set": row["set"],
            "perturbation": row.get("perturbation"),
            "label": {v: row[v] == "yes" for v in VERDICTS},
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "model_answer": row["model_answer"],
            "cited_chunks": row["cited_chunks"],
        }
        | try_judge(client, settings, row, chunks)
        for row in load_rows(settings.dataset_dir)
    ]


def judge_answer_row(
    client: OpenAI,
    settings: Settings,
    row: Mapping[str, Any],
    chunks: Mapping[str, Chunk],
    budget: Budget | None = None,
) -> dict[str, Any]:
    """The final verdict for one row of an answer run."""
    result: dict[str, Any] = {
        "id": row["id"],
        "type": row["type"],
        "hit": row.get("hit"),
        "question": row["question"],
        "expected_answer": row["expected_answer"],
    }
    if "answer" not in row:
        return result | {"error": row.get("error", "no answer")}
    result |= {"model_answer": row["answer"], "answerable": row["answerable"]}
    unanswerable = row["type"] == UNANSWERABLE
    if not row["answerable"]:
        return result | {"correct": unanswerable, "grounded": None}
    seen = row["passages"]
    cited = [seen[n - 1] for n in row["cited"] if 1 <= n <= len(seen)]
    if any(p["id"] not in chunks or chunks[p["id"]].text != p["text"] for p in cited):
        return result | {"error": "the chunks changed since this answer run"}
    judged = try_judge(
        client,
        settings,
        {
            "id": row["id"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "model_answerable": True,
            "model_answer": row["answer"],
            "cited_chunks": [p["id"] for p in cited],
        },
        chunks,
        budget,
    )
    if "error" in judged:
        return result | judged
    return (
        result
        | judged
        | {
            "correct": judged["verdict"]["correct"] and not unanswerable,
            "grounded": judged["verdict"]["grounded"],
            "cited_chunks": [p["id"] for p in cited],
        }
    )


def score(results: Sequence[dict[str, Any]], verdict: str) -> dict[str, tuple[int, int]]:
    """(numerator, denominator) for agreement, bad answers caught and good ones failed."""
    pairs = [(r["label"][verdict], r["verdict"][verdict]) for r in results if "verdict" in r]
    bad = [got for label, got in pairs if not label]
    good = [got for label, got in pairs if label]
    return {
        "agreement": (sum(label == got for label, got in pairs), len(pairs)),
        "caught": (sum(not got for got in bad), len(bad)),
        "false_alarms": (sum(not got for got in good), len(good)),
    }


def summarize_labels(results: Sequence[dict[str, Any]]) -> str:
    lines = []
    for name in (*LABEL_FILES, "all"):
        group = [r for r in results if name in ("all", r["set"])]
        lines.append(f"{name} ({len(group)} rows)")
        for verdict in VERDICTS:
            s = {key: f"{k}/{n}" for key, (k, n) in score(group, verdict).items()}
            lines.append(
                f"  {verdict:<9} agreement {s['agreement']:<6} bad caught {s['caught']:<6} "
                f"good failed {s['false_alarms']}"
            )
    lines.append("disagreements (label -> judge):")
    wrong = [
        f"  {r['id']} {v}: {r['label'][v]} -> {r['verdict'][v]}"
        + (f" ({r['perturbation']})" if r["perturbation"] else "")
        for r in results
        if "verdict" in r
        for v in VERDICTS
        if r["label"][v] != r["verdict"][v]
    ]
    lines += wrong or ["  none"]
    done = [r for r in results if "verdict" in r]
    costs = [r["cost_usd"] for r in done if r["cost_usd"] is not None]
    lines.append(
        f"{sum(r['input_tokens'] for r in done)} input + "
        f"{sum(r['output_tokens'] for r in done)} output tokens"
        + (f", ${sum(costs):.4f}" if costs else " (cost unknown)")
    )
    failed = [r["id"] for r in results if "error" in r]
    if failed:
        lines.append(f"FAILED, not judged (not counted above): {', '.join(failed)}")
    return "\n".join(lines)


def failure(result: Mapping[str, Any]) -> str:
    """'retrieval' or 'generation' for a wrong answer."""
    return "retrieval" if result["hit"] is False else "generation"


def summarize_run(results: Sequence[dict[str, Any]]) -> str:
    done = [r for r in results if "correct" in r]
    lines = [f"{'type':<13}{'correct':>9}{'grounded':>10}{'refused':>9}"]
    for name in [*sorted({r["type"] for r in done}), "TOTAL"]:
        group = [r for r in done if name in ("TOTAL", r["type"])]
        answered = [r for r in group if r["grounded"] is not None]
        correct = f"{sum(r['correct'] for r in group)}/{len(group)}"
        grounded = f"{sum(r['grounded'] for r in answered)}/{len(answered)}"
        lines.append(f"{name:<13}{correct:>9}{grounded:>10}{len(group) - len(answered):>9}")
    for stage in ("retrieval", "generation"):
        ids = [r["id"] for r in done if not r["correct"] and failure(r) == stage]
        lines.append(f"wrong, {stage}: {len(ids)}  {', '.join(ids)}")
    ungrounded = [r["id"] for r in done if r["grounded"] is False]
    lines.append(f"not grounded: {', '.join(ungrounded) or 'none'}")
    costs = [r["cost_usd"] for r in done if r.get("cost_usd") is not None]
    lines.append(f"judge cost: ${sum(costs):.4f}")
    failed = [r["id"] for r in results if "error" in r]
    if failed:
        lines.append(f"FAILED, no verdict (not counted above): {', '.join(failed)}")
    return "\n".join(lines)


def judge_folder(metadata: Mapping[str, Any]) -> Path:
    """The configuration of a report: which judge, and for `run` which answers it judged."""
    judged_by = f"{metadata['judge_model']}-{metadata['prompt_version']}"
    if "answer_run" not in metadata:
        return Path("labels") / judged_by
    return Path("run") / str(metadata.get("answer_config", "unknown")) / judged_by


def _quote(text: str) -> str:
    return "> " + text.replace("\n", "\n> ")


def _row_markdown(row: Mapping[str, Any], chunks: Mapping[str, Chunk]) -> str:
    if "label" in row:
        marks = [
            f"disagrees with the label on {v}"
            for v in VERDICTS
            if "verdict" in row and row["verdict"][v] != row["label"][v]
        ]
    else:
        marks = [f"wrong, {failure(row)}"] if row.get("correct") is False else []
        marks += ["not grounded"] if row.get("grounded") is False else []
    title = f"## {row['id']}" + (f": {', '.join(marks)}" if marks else "")
    parts = [title + "\n", f"**Q:** {row['question']}\n"]
    parts.append(f"**Expected:** {row['expected_answer']}\n")
    if "model_answer" in row:
        parts.append(f"**Got:** {row['model_answer']}\n")
    if "label" in row:
        label = ", ".join(f"{v}={row['label'][v]}" for v in VERDICTS)
        kind = f" ({row['perturbation']})" if row["perturbation"] else ""
        parts.append(f"**Label:** {label}{kind}\n")
    if "error" in row:
        parts.append(f"**Not judged:** {row['error']}\n")
    elif "verdict" in row:
        for v in VERDICTS:
            reason = row["verdict"][f"{v}_reasoning"]
            parts.append(f"**Judge, {v}={row['verdict'][v]}:** {reason}\n")
    else:
        parts.append(f"**Refusal, settled by code:** correct={row['correct']}\n")
    for chunk_id in row.get("cited_chunks", []):
        text = chunks[chunk_id].text if chunk_id in chunks else "(no longer in the dataset)"
        parts.append(f"**Cited passage** ({chunk_id}):\n\n{_quote(text)}\n")
    return "\n".join(parts)


def markdown(
    metadata: Mapping[str, Any],
    results: Sequence[dict[str, Any]],
    chunks: Mapping[str, Chunk],
    summary: str,
) -> str:
    judged = f", answers of {metadata['answer_run']}" if "answer_run" in metadata else ""
    head = (
        f"# Judge report: {metadata['judge_model']}, prompt {metadata['prompt_version']}"
        f"{judged}\n\n```\n{summary}\n```\n"
    )
    return "\n".join([head, *(_row_markdown(r, chunks) for r in results)])


def write_report(
    prefix: str,
    metadata: dict[str, Any],
    results: list[dict[str, Any]],
    chunks: Mapping[str, Chunk],
    summary: str,
) -> Path:
    """Write the .jsonl and .md, then archive earlier reports of the same configuration."""
    out_dir = PROJECT_DIR / "results" / "judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}-{datetime.now():%Y%m%d-%H%M%S-%f}.jsonl"
    lines = [json.dumps({"metadata": metadata})]
    lines += [json.dumps(r, ensure_ascii=False) for r in results]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text(
        markdown(metadata, results, chunks, summary), encoding="utf-8"
    )
    print(summary)
    return archive.archive_previous(out_dir, path, "judge-*.jsonl", judge_folder)


def report_labels(client: OpenAI, settings: Settings) -> Path:
    metadata = run_metadata(settings)
    results = judge_labels(client, settings)
    summary = summarize_labels(results)
    return write_report(
        "judge-labels", metadata, results, load_passages(settings.dataset_dir), summary
    )


def report_run(client: OpenAI, settings: Settings, answers: Path) -> Path:
    _, *rows = (json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines())
    answered = load_metadata(answers)
    metadata = run_metadata(settings) | {
        "answer_run": answers.name,
        "answer_run_sha256": file_sha256(answers),
    }
    if answered:
        metadata["answer_config"] = str(archive.config_folder(answered))
        # a report on a run against a stale index is as mislabelled as the run itself
        metadata["index_matches_settings"] = answered.get("index_matches_settings", True)
    chunks = load_chunks(settings)
    budget = Budget.from_settings(settings)
    results: list[dict[str, Any]] = []
    for row in rows:
        try:
            results.append(judge_answer_row(client, settings, row, chunks, budget))
        except BudgetExceeded as error:  # stop cleanly: keep the verdicts already paid for
            log.error("stopping: %s", error)
            metadata["stopped_early"] = str(error)
            break
    return write_report("judge-run", metadata, results, chunks, summarize_run(results))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.judge_report")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("labels", help="compare the judge with the labelled answers")
    run_parser = commands.add_parser("run", help="judge the answers of an answer run")
    run_parser.add_argument("answers", type=Path, help="the .jsonl of `evals --answers`")
    args = parser.parse_args(argv)  # fail on bad usage before any paid call
    configure_logging()
    settings = load_settings_or_exit()
    client = make_client(settings)
    if args.command == "labels":
        path = report_labels(client, settings)
    else:
        path = report_run(client, settings, args.answers)
    print(f"Results: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
