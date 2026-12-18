"""Run the golden Q&A set against the live index: retrieval scores always,
generated answers if asked. Writes results/ (gitignored) and prints a summary.

Answer quality is reviewed by hand (results/*.md); there is no LLM-as-judge yet.
"""

import json
import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from evals import archive
from evals import metadata as metadata_
from evals.metrics import RETRIEVAL_TYPES, doc_metrics, evidence_metrics, expected_codes
from rag import generate
from rag.config import PROJECT_DIR, Settings
from rag.openai_client import make_client
from rag.retrieval import build_retriever

log = logging.getLogger(__name__)


def run(settings: Settings, with_answers: bool) -> Path:
    qa = yaml.safe_load((settings.dataset_dir / "qa.yaml").read_text(encoding="utf-8"))
    client = make_client(settings) if with_answers else None

    retriever = build_retriever(settings)
    live, expected = retriever.count(), metadata_.expected_chunk_count(settings)
    metadata = metadata_.run_metadata(settings, live, expected)
    warning = metadata_.stale_index_warning(live, expected)
    if warning:
        log.warning(warning)
    label = (
        f"{retriever.name}, top-{settings.top_k}, chunks of up to "
        f"{settings.chunk_max_words} words (overlap {settings.chunk_overlap_words}, "
        f"min {settings.chunk_min_words})"
    )
    rows = []
    for item in qa:
        hits = retriever.search(item["question"], settings.top_k)
        row: dict[str, Any] = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "expected_answer": item["answer"].strip(),
            "retrieved": [f"{h.chunk.id} ({h.score:.4f}) {h.chunk.section[:40]}" for h in hits],
        }
        if item["type"] in RETRIEVAL_TYPES:
            row |= doc_metrics(expected_codes(item["sources"]), [h.chunk.doc_code for h in hits])
            row |= evidence_metrics(
                item["evidence"],
                [h.chunk.text for h in hits],
                [h.chunk.doc_code for h in hits],
                expected_codes(item["sources"]),
            )
        if client is not None:
            ans = generate.answer(client, settings, item["question"], hits)
            row |= {
                "answer": ans.text,
                "cited": ans.cited,
                "invalid_citations": ans.invalid_citations,
                "input_tokens": ans.input_tokens,
                "output_tokens": ans.output_tokens,
                "cost_usd": ans.cost_usd,
            }
        rows.append(row)
        log.info("%s done", item["id"])

    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")  # unique even back to back
    jsonl = out_dir / f"eval-{stamp}.jsonl"
    lines = [json.dumps({"metadata": metadata}, ensure_ascii=False)]
    lines += [json.dumps(r, ensure_ascii=False) for r in rows]
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"eval-{stamp}.md").write_text(markdown(rows, label), encoding="utf-8")
    print(summary(rows, label))
    return archive.archive_previous(out_dir, jsonl)


def summary(rows: list[dict[str, Any]], label: str) -> str:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if "hit" in r:
            by_type[r["type"]].append(r)
    scored = [r for group in by_type.values() for r in group]
    n = len(scored)
    lines = [
        f"Retrieval [{label}], {n} questions. "
        "Chunk level = the passages needed to answer were retrieved:"
    ]
    for t, group in sorted(by_type.items()):
        lines.append(
            f"  {t:<10} chunk-level hit {sum(r['hit'] for r in group)}/{len(group)}"
            f"   (document-level {sum(r['doc_hit'] for r in group)}/{len(group)})"
        )
    lines.append(
        f"  TOTAL      chunk-level hit {sum(r['hit'] for r in scored)}/{n}"
        f"   MRR {sum(r['reciprocal_rank'] for r in scored) / n:.2f}"
        f"      (document-level {sum(r['doc_hit'] for r in scored)}/{n},"
        f" MRR {sum(r['doc_rr'] for r in scored) / n:.2f})"
    )
    lines.append(
        "  chunk-level misses: "
        + (
            ", ".join(f"{r['id']} ({r['evidence_found']})" for r in scored if not r["hit"])
            or "none"
        )
    )
    if any("answer" in r for r in rows):
        tin = sum(r["input_tokens"] for r in rows)
        tout = sum(r["output_tokens"] for r in rows)
        costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        lines.append(
            f"Generation: {tin} input + {tout} output tokens"
            + (f", ${sum(costs):.4f}" if costs else " (set prices in .env for cost)")
        )
        bad = [r["id"] for r in rows if r["invalid_citations"]]
        uncited = [r["id"] for r in rows if not r["cited"]]
        lines.append(
            f"  invalid citations: {', '.join(bad) or 'none'}"
            f"   no citations: {', '.join(uncited) or 'none'}"
        )
    return "\n".join(lines)


def markdown(rows: list[dict[str, Any]], label: str) -> str:
    parts = [f"# Eval run: {label}\n"]
    for r in rows:
        parts.append(f"## {r['id']} ({r['type']})\n\n**Q:** {r['question']}\n")
        parts.append(f"**Expected:** {r['expected_answer']}\n")
        if "answer" in r:
            parts.append(f"**Got:** {r['answer']}\n")
        if "hit" in r:
            parts.append(
                f"**Retrieval:** hit={r['hit']} evidence={r['evidence_found']} "
                f"(document-level hit={r['doc_hit']})\n"
            )
        parts.append("**Retrieved:**\n" + "\n".join(f"- {x}" for x in r["retrieved"]) + "\n")
    return "\n".join(parts)
