"""Run the golden Q&A set against the live index: retrieval scores always,
generated answers if asked. Writes results/ (gitignored) and prints a summary.

Code checks refusals and citations (evals/checks.py). Correctness and groundedness are
judged afterwards, by evals/judge_report.py.
"""

import json
import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI, OpenAIError

from evals import archive, checks
from evals import metadata as metadata_
from evals import split as split_
from evals.metrics import RETRIEVAL_TYPES, doc_metrics, evidence_metrics, expected_codes
from rag import generate
from rag.budget import Budget, BudgetExceeded
from rag.config import PROJECT_DIR, Settings
from rag.openai_client import make_client
from rag.retrieval import Retriever, SearchHit, build_retriever
from rag.retrieval.rerank import RerankingRetriever

log = logging.getLogger(__name__)


def run(
    settings: Settings,
    with_answers: bool,
    split: str = "all",
    ids: Sequence[str] | None = None,
) -> Path:
    """Run the eval on one part of the golden set: `development` (to tune on), `held_out`
    (to decide whether a finished change stays) or `all` (see evals/split.py). `ids` keeps
    only those questions (for a paid answer run on a few; unknown ids are an error)."""
    qa = split_.select(
        yaml.safe_load((settings.dataset_dir / "qa.yaml").read_text(encoding="utf-8")),
        split,
        settings.dataset_dir,
    )
    if ids:
        unknown = sorted(set(ids) - {q["id"] for q in qa})
        if unknown:
            raise ValueError(f"not in the {split} part of the golden set: {', '.join(unknown)}")
        qa = [q for q in qa if q["id"] in set(ids)]
    client = make_client(settings) if with_answers else None

    budget = Budget.from_settings(settings)
    retriever = build_retriever(settings, budget)
    live, expected = retriever.count(), metadata_.expected_chunk_count(settings)
    metadata = metadata_.run_metadata(settings, live, expected, with_answers, split, len(qa), ids)
    warning = metadata_.stale_index_warning(live, expected)
    if warning:
        log.warning(warning)
    label = (
        f"{retriever.name}, top-{settings.top_k}, chunks of up to "
        f"{settings.chunk_max_words} words (overlap {settings.chunk_overlap_words}, "
        f"min {settings.chunk_min_words})"
    )
    rows: list[dict[str, Any]] = []
    for item in qa:
        try:
            rows.append(question_row(retriever, client, settings, item, budget))
        except BudgetExceeded as error:  # stop cleanly: keep the rows already paid for
            log.error("stopping after %d of %d questions: %s", len(rows), len(qa), error)
            metadata["stopped_early"] = f"{error}; {len(rows)} of {len(qa)} questions done"
            break
        log.info("%s done", item["id"])

    reranker = find_reranker(retriever)
    if reranker is not None:
        metadata["rerank_usage"] = {
            "calls": reranker.calls,
            "fallbacks": reranker.fallbacks,
            "input_tokens": reranker.input_tokens,
            "output_tokens": reranker.output_tokens,
            "cost_usd": reranker.cost_usd(),
        }
    out_dir = PROJECT_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")  # unique even back to back
    jsonl = out_dir / f"eval-{stamp}.jsonl"
    lines = [json.dumps({"metadata": metadata}, ensure_ascii=False)]
    lines += [json.dumps(r, ensure_ascii=False) for r in rows]
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"eval-{stamp}.md").write_text(markdown(rows, label), encoding="utf-8")
    print(summary(rows, label))
    if "stopped_early" in metadata:
        print(f"STOPPED EARLY: {metadata['stopped_early']}")
    if reranker is not None:
        print(f"Re-ranking: {metadata['rerank_usage']}")
    return archive.archive_previous(out_dir, jsonl)


def question_row(
    retriever: Retriever,
    client: OpenAI | None,
    settings: Settings,
    item: dict[str, Any],
    budget: Budget,
) -> dict[str, Any]:
    """Retrieval scores for one question, plus its answer when a client is given."""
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
        row |= answer_row(client, settings, item, hits, budget)
    return row


def find_reranker(retriever: Retriever) -> RerankingRetriever | None:
    """The re-ranking step inside a (possibly wrapped) retriever, for its token counts."""
    while True:
        if isinstance(retriever, RerankingRetriever):
            return retriever
        inner = getattr(retriever, "inner", None)
        if inner is None:
            return None
        retriever = inner


def answer_row(
    client: OpenAI,
    settings: Settings,
    item: dict[str, Any],
    hits: list[SearchHit],
    budget: Budget | None = None,
) -> dict[str, Any]:
    """Generate and check one answer. A failed call is recorded, not raised: the answers
    already paid for must not be lost because question 90 failed."""
    started = time.perf_counter()
    try:
        ans = generate.answer(client, settings, item["question"], hits, budget)
    except (generate.AnswerError, OpenAIError) as error:
        log.error("%s: no answer: %s", item["id"], error)
        return {"error": f"{type(error).__name__}: {error}"}
    latency = time.perf_counter() - started  # includes the client's retries
    checked = checks.check_answer(
        ans.answerable, ans.text, ans.cited, ans.invalid_citations, item["type"]
    )
    return checked | {
        "answer": ans.display if ans.answerable or not ans.text else f"{ans.display} | {ans.text}",
        "answerable": ans.answerable,
        "cited": ans.cited,
        "invalid_citations": ans.invalid_citations,
        "input_tokens": ans.input_tokens,
        "output_tokens": ans.output_tokens,
        "cost_usd": ans.cost_usd,
        "tool_calls": [{"expression": t.expression, "result": t.result} for t in ans.tool_calls],
        "latency_s": round(latency, 3),
        # the text the model saw, so groundedness can be judged without re-running
        "passages": [{"id": h.chunk.id, "text": h.chunk.text} for h in hits],
    }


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
    answered = [r for r in rows if "answer" in r]
    failed = [r["id"] for r in rows if "error" in r]
    if answered:
        tin = sum(r["input_tokens"] for r in answered)
        tout = sum(r["output_tokens"] for r in answered)
        costs = [r["cost_usd"] for r in answered if r["cost_usd"] is not None]
        lines.append(
            f"Generation: {tin} input + {tout} output tokens"
            + (f", ${sum(costs):.4f}" if costs else " (set prices in .env for cost)")
        )
        lines += checks.summarize(answered)
        lines.append(checks.latency_line([r["latency_s"] for r in answered]))
    if failed:
        lines.append(f"  FAILED, no answer (not counted above): {', '.join(failed)}")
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
        for n, passage in enumerate(r.get("passages", []), start=1):
            if n in r.get("cited", []):
                quoted = passage["text"].replace("\n", "\n> ")
                parts.append(f"**Cited passage [{n}]** ({passage['id']}):\n\n> {quoted}\n")
    return "\n".join(parts)
