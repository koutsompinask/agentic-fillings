# tender-rag: minimal RAG over a tender pack

Week 1 of Phase 2. Question answering with citations over
`data/foyle-ferry-2026` (not bundled, see its README), using Elasticsearch keyword search (BM25)
and an OpenAI model.

```
question ─► Elasticsearch BM25 (top 5 chunks) ─► prompt with numbered passages ─► OpenAI ─► answer with [n] citations
```

## Layout

```
src/rag/       the application package (installed as `rag`)
  config.py      validated settings (pydantic-settings): environment, then .env, then defaults
  chunking.py    load text, split into chunks
  store.py       Elasticsearch: index, bulk load, BM25 search
  generate.py    prompt, OpenAI call, citation check
  cli.py         the `rag` command
evals/         development tooling, not shipped with the package
  metrics.py     pure scoring functions
  runner.py      runs qa.yaml against the live index, writes results/
tests/         unit tests, no network (plus a check that the golden set fits the chunker)
```

## Setup

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
# 1. get the tender pack: see data/foyle-ferry-2026/README.md
# 2. extract text:  uv run tools/extract_text.py
cp .env.example .env              # add OPENAI_API_KEY; set a monthly limit in the OpenAI dashboard
docker compose up -d --wait       # Elasticsearch 9.5.7 on localhost:9200 (512 MB heap)
uv sync
uv run rag index                  # chunk the text files and build the index
```

## Use

```bash
uv run rag search "What insurance cover is required?"   # retrieval only, free
uv run rag ask "What insurance cover is required?"      # cited answer, costs tokens
uv run python -m evals                                  # retrieval metrics on qa.yaml, free
uv run python -m evals --answers                        # plus generated answers
docker compose down                                     # stop Elasticsearch
```

Eval results go to `results/` (gitignored): a `.jsonl` file per run and a
`.md` file to read the answers next to the expected ones.

## Configuration

All settings are environment variables, optionally in `.env` (see `.env.example`).
They are validated at startup, so a bad value (`TOP_K=0`, a half-set price pair, a
missing dataset) stops the command with one readable line. The API key is held as a
secret and never appears in logs or `repr`. Generation needs `OPENAI_API_KEY` and a
funded OpenAI account; retrieval and evaluation work without either.

## Retrieval backends

`src/rag/retrieval/` holds one class per search technique behind the `Retriever`
protocol (`base.py`): `reset`, `add`, `search`. `Bm25Retriever` (Elasticsearch) is
implemented. `VectorRetriever` (pgvector, `text-embedding-3-small`) is the Week 2 task.
Choose with `RETRIEVER=bm25|vector|hybrid` or `--retriever`; after switching, run `rag index`.

`docker compose up -d --wait` starts both services. Postgres is on host port 5433.
The backend contract tests (`tests/test_retriever_contract.py`) need the services and
skip themselves without them; `uv run pytest -m "not integration"` runs only the rest.

## Development

```bash
uv run pytest                     # unit tests, no network
uv run ruff check . && uv run ruff format --check .
uv run mypy src evals tests       # strict
```

## Model

Default `gpt-6-luna` ($0.10 / $0.50 per 1M tokens, checked 2026-12-11): about
$0.005 per full eval run. Compare once against `gpt-6.1-terra` ($1.00 / $5.00) by
setting `OPENAI_MODEL` and prices in `.env`, and keep the cheaper one unless the
eval shows a real quality gap.

## Design choices

| Choice | Why |
|---|---|
| Chunks of up to 250 words, whole lines | Lines are paragraphs or table rows; never cut one mid-row. |
| A chunk ends early at a heading (once it has 80 words), no overlap there | One chunk, one topic. A new topic does not need the previous one repeated. |
| 40-word overlap only when a chunk ends because it is full | Keeps a fact that spans a mid-section boundary whole. |
| Each chunk labelled with the heading of its first *new* line | Section numbers were lost in extraction; the heading is the citation. |
| `english` analyzer | Stemming matches "tenders" to "tender". |
| Headings get no extra search weight | Tried `section^2`: it hurt (see below). |
| Passages numbered `[1]..[5]` in the prompt, citations checked in code | A citation to a passage that does not exist is a detectable failure. |
| `store=False` on the OpenAI call | Don't keep tender content on the provider's side. |
| Timeouts and retries on both clients | Hung calls fail fast; rate limits and 5xx are retried with backoff. |

## Results: retrieval, BM25 (baseline, 2026-12-15)

Scored at **chunk level**: a question is a hit only if every `evidence` string from
`qa.yaml` appears in some retrieved chunk, i.e. the passages needed to answer were found.

| Top-k | Questions answerable from the retrieved chunks (of 15) |
|---|---|
| 3 | 5 |
| **5** (what the app uses) | **8** (MRR 0.43) |
| 10 | 11 |
| 20 | 14 |

By type at top 5: lookup 4/8, multi_doc 2/2, reasoning 1/3, table 1/2.

**Earlier numbers were too generous.** The first version scored retrieval per
document ("did any chunk come from the right document?") and reported 14/15, later
13/15 (MRR 0.63). That counted q01 as a hit although the chunk holding the date
(`rft#0`) was nowhere in the top 5 (it ranks 26th); the model would have answered
"as specified on the title page". The document-level score is still printed next to
the chunk-level one for comparison.

Where the missing evidence ranks (BM25 position among all chunks):

| Question | Rank of the answer chunk | Why keyword search misses it |
|---|---|---|
| q01 deadline for submitting tenders | 26 | the document says "Closing Date for Tender Submissions" |
| q03 how many bidders go to negotiation | 7 | "bidders" vs "tenderers" |
| q14 how long must a tender remain valid | 6 | "remain valid" vs "Tender Validity period" |
| q10 commercial risk, how is operator paid | 8 | "commercial" vs "economic risk" |
| q08 maximum possible length of the contract | 12 | "length" vs "term ... period of Eight (8) years" |
| q13 busiest month, passengers | 11 | table columns say "PAX" / "POB" |
| q15 EUR 180k turnover, can we still bid | 16 and 18 | "still bid" vs "rely on the resources of other entities" |

Every miss is the same failure: the question and the document use different words for
the same idea. Stemming cannot fix it; vector search (week 2) is designed for it. The
target for next week: chunk-level hit at top 5 above 8/15, measured on this same set.

What the earlier experiments taught:

- **Boosting the heading backfired.** With accurate headings, `section^2` pulled in chunks
  titled "Route risk assessment" or "Passenger Rights and Accessibility" above the ones
  that answered. Plain weight is used.
- **Structure-aware chunking fixed the citation labels** (34 of 52 Request-for-Tender
  chunks had a wrong or incomplete section before), not the ranking.

## Results: generation (baseline, 2026-12-15)

`gpt-6-luna`, top 5 chunks, all 16 questions: 21,758 input + 1,865 output tokens,
**$0.0031** per run. Answers graded by hand against `qa.yaml`:

| Outcome | Questions |
|---|---|
| Correct and grounded | q02, q04, q05, q07, q09, q11, q12 |
| Correct for the question asked (golden answer asked for more) | q06 |
| Correct refusal of an unanswerable question | q16 |
| Partial | q03 (procedure right, number of bidders missing), q10 (said risk is not stated; it is) |
| No useful answer | q01, q08, q13, q14, q15 |

**9 good, 2 partial, 5 no answer.** Retrieval and generation separate cleanly:

- Every question where retrieval found the evidence (8 of 8) was answered correctly.
- All 7 retrieval misses gave a refusal, a hedge or a partial answer. None gave an
  invented fact: the model said "not stated" (the exact sentence in the prompt) or
  hedged. q01 answered "specified on the title page, which is not included in the
  provided passages".
- So the bottleneck is search, not the prompt or the model. Refusals are detectable by
  the exact refusal sentence: q08, q13, q14, q15 are retrieval failures, q16 is correct.

Weaknesses this run shows:

- **A valid citation does not prove support.** `parse_citations` only checks that the
  numbers exist. q03 cites passage [4] for "the documents do not state how many bidders",
  a claim of absence no passage can support. Checking that a passage supports a claim
  needs a judge model (Zoomcamp module 04).
- **Citation spraying.** q05 and q11 cite three passages for one fact.
- **Golden answers can ask for more than the question.** q06 asks for weightings; the
  expected answer also lists marks and minimum scores. Keep expected answers to what the
  question needs.

Next week, with vector search: retrieval above 8/15 at top 5, and q01, q08, q14, q15
answered.

## Results: retriever x chunk size (2026-12-15)

BM25, vector and hybrid (reciprocal rank fusion, below).

Same 15 retrievable questions, top 5. Chunk level = every evidence string of the question
is inside the 5 retrieved chunks. 120-word runs use overlap 20 and minimum 40. No evidence
string is split by the smaller chunks (checked).

| | 250-word chunks (154) | 120-word chunks (297) |
|---|---|---|
| **BM25** | 8/15, MRR 0.43 | 9/15, MRR 0.57 |
| **Vector** (`text-embedding-3-small`) | 11/15, MRR 0.61 | **11/15, MRR 0.77** |
| **Hybrid** (BM25 + vector, RRF) | 11/15, MRR 0.59 | 11/15, MRR 0.69 |

Generation, same runs (`gpt-6-luna`, 16 questions):

| | Questions answered (not refused) | Input tokens | Cost |
|---|---|---|---|
| BM25, 250 | 10 | 21,758 | $0.0032 |
| Vector, 250 | 11 | 21,467 | $0.0029 |
| BM25, 120 | 11 | 12,283 | $0.0020 |
| Vector, 120 | **15** | 12,564 | $0.0022 |
| Hybrid, 250 | 13 | 21,668 | $0.0030 |
| Hybrid, 120 | **15** | 12,412 | $0.0021 |

What the numbers say:

- **Vector beats BM25 on meaning questions:** 11 vs 8-9 of 15. All three reasoning questions
  and both table questions are found at 250 words. Document-level hit is 15/15.
- **Smaller chunks rank the right passage higher** (vector MRR 0.61 to 0.77) and cost about
  40% less per answer (fewer tokens in the prompt). They do not find more questions: the
  four vector-250 misses became four different misses (q10, q05, q06, q15). Multi-part
  questions need several evidence strings in 5 chunks, and small chunks spread them out.
- **Vector at 250 lost three questions BM25 had** (q02, q04, q10): exact-term lookups
  ("clarification", "turnover"). Vector at 120 recovered q02 and q04. Hybrid search is
  still the candidate fix for the rest.
- **Hybrid did not beat vector alone on this set.** Same hits (11/15), lower MRR
  (0.59 vs 0.61, 0.69 vs 0.77). Where each retriever places the chunk that completes the
  evidence (250 words, rank in top 50; "1" is best):

  | question | BM25 | vector | hybrid |
  |---|---|---|---|
  | q13 (table lookup) | 11 | 1 | 2 |
  | q10 (commercial risk) | 8 | 39 | 13 |
  | q04 (turnover) | 4 | 6 | 2 |
  | q02 (clarifications) | 4 | 33 | 9 |

  Fusion with equal weights is a hedge. It rescues questions one retriever fails (q02:
  vector 33 to hybrid 9, q10: 39 to 13) and it beats both on q04. But when one retriever
  is right at rank 1 and the other is not (q13, q01 at 120 words: vector 1, BM25 19, hybrid
  14), the weaker retriever drags the result down. Vector is stronger on most of these
  questions, so the hedge costs more than it saves. Hybrid's value is robustness against
  a retriever failing outright, which a 15-question set cannot show well.
- **Not tuned.** RRF weights, `k=60` and 20 candidates are defaults. Tuning on 15 questions
  would overfit; a larger golden set (planned, 20-30) comes first.
- **Caveats:** 15 questions, so one question is 6.7 points; 8 vs 9 is noise, 8 vs 11 is
  suggestive, and the MRR gap is the stronger signal. Top 5 of 120-word chunks gives the
  model half the text of top 5 of 250-word chunks, so "smaller chunks" and "less context"
  are confounded. Answers were counted as answered or refused, not graded for correctness
  by hand; q06 (Vector, 120) omits criteria A and E.

## Known limits

- Heading detection is a heuristic (short, title-cased, no URL, no final punctuation).
  Contract clauses ("1.5.2Maintain...") are not recognised as headings, so they
  inherit the last real heading ("WHEREAS").
- Sections under 80 words are merged into the next chunk, so a chunk can contain
  several headings; it is labelled by the first.
- Evidence strings are exact text; a rewrite of the documents or extractor means re-checking
  them (`tests/test_golden_set.py` fails if one no longer sits inside a chunk).
- 15 questions is a small set: differences of one question are not conclusions.
- Answer quality is reviewed by hand; LLM-as-judge comes with Zoomcamp module 04.
