# agentic-fillings

Question answering over SEC 10-K annual reports, built in stages.

Analysts, auditors and investors look for answers scattered across hundreds of pages of
text and tables: *What were total net sales? How many people does the company employ? How
does one company's capital spending compare with another's?* The goal of this project is a
reliable, observable, deployed system that finds the passage, answers only from it, shows
the source, and says so when the filings do not contain the answer. The final shape
includes a workflow assistant with human approval; it is not a chatbot.

**Where it stands:** stage 1, the retrieval foundation, is done and measured on ten 10-K
filings. It retrieves the relevant passages, asks an LLM to answer **only from them**, cites
the passage numbers, and refuses when the passages do not say. Later stages are planned,
not built; see the [roadmap](#roadmap).

```
                    ┌─ BM25 (Elasticsearch) ───┐
question ─► retriever ─ vector (pgvector)      ├─► top-5 chunks ─► prompt with [1]..[5] ─► OpenAI ─► answer + citations
                    └─ hybrid (RRF of both) ───┘
```

## Roadmap

The project grows in stages. Each stage ends with something runnable and measured on the
same golden question set, so progress is evidence, not claims. Scope can change when the
evaluation says so.

| Stage | Focus | Status |
|---|---|---|
| 1. Retrieval foundation | Chunking, BM25 / vector / hybrid retrievers behind one protocol, golden Q&A set, evaluation harness, cited answers | **Done** (this README) |
| 2. Document service | FastAPI API, document upload and ingestion, PostgreSQL persistence, authentication, stored citations and traces, table-aware chunking, evaluation in CI | Planned |
| 3. Workflow assistant | Filing tasks (for example building a comparison of figures across companies, each traced to its source row) as a deterministic-first workflow with limited tools, persisted state, human approval before consequential steps, audit trail, and its own evaluation set. Agentic behaviour only where it earns its place | Planned |
| 4. Deployment and operations | Cloud deployment with infrastructure as code, CI/CD, secrets handling, backups, monitoring, cost controls | Planned |
| 5. Integration | Fitting the AI capability into a conventional business backend, with service boundaries only where requirements justify them | Planned |

## Stage 1 results

Ten 10-K filings (770,000 words), 100 answerable questions, top 5 chunks. A question counts
only if every evidence string needed to answer it is inside the retrieved chunks. 95%
confidence intervals in brackets.

| Retriever | 250-word chunks | 120-word chunks |
|---|---|---|
| BM25 | 61% (51-70), MRR 0.49 | 54% (44-63), MRR 0.41 |
| Vector (`text-embedding-3-small`) | 72% (63-80), MRR 0.57 | 57%, MRR 0.43 * |
| Hybrid (reciprocal rank fusion) | **84% (76-90), MRR 0.63** | 59%, MRR 0.48 * |

\* measured before the golden-set correction of 2026-12-18 and not re-run. That correction was
prompted by a hybrid run and favours hybrid; see [docs/evaluation.md](docs/evaluation.md).

- With 250-word chunks hybrid beats BM25 clearly (p<0.001). Its margin over vector is
  suggestive, not proven (p=0.10 before the correction; the lower value after it is
  biased). Finding the right filing is solved (96-100%); finding the right passage inside it is
  not.
- Smaller chunks made things **worse**, mainly for table questions. The gap is partly
  confounded (half the text in the top 5, three questions that cannot fit in a small
  chunk).
- Questions the model drafted from the filing's own wording are easier than everyday
  phrasing: hybrid finds 87% of the drafted ones and 71% of the hand-written ones.
- Table rows lose their column headers in extraction, so some answers depend on a header
  the retriever never sees. Fixing that is the next engineering step.

**Limits of this evidence.** The golden set was drafted by a language model and a
language model reviewed it; no finance expert has. One answer run has been checked by code
(all 7 unanswerable questions refused, no invalid citations), but answer correctness has not
been measured. Method and caveats are in
[docs/evaluation.md](docs/evaluation.md); how the questions were made is in
[data/sec-10k/README.md](data/sec-10k/README.md).

## Setup

Needs Docker and [uv](https://docs.astral.sh/uv/). The filings are **not bundled**: the SEC
allows copying its public information, but its policy does not address the filers' own
copyright, so the repository ships a download script, the manifest and SHA-256 hashes.

```bash
uv sync
export SEC_USER_AGENT="agentic-fillings you@example.org"   # EDGAR asks for a contact address
uv run python -m tools.sec_10k fetch && uv run python -m tools.sec_10k extract   # ~3 min, 46 MB
cp .env.example .env              # add OPENAI_API_KEY; set a monthly limit in the OpenAI dashboard
docker compose up -d --wait       # Elasticsearch 9.5 and PostgreSQL 18 with pgvector
uv run rag index                  # chunk the text, build the index for the chosen retriever
```

## Use

```bash
uv run rag search "How many employees does Walmart have?"    # retrieval only, free
uv run rag ask "How many employees does Walmart have?"       # cited answer, costs tokens
uv run rag ask --retriever vector "What were Apple's total net sales in fiscal 2026?"
uv run python -m evals                                   # retrieval metrics on qa.yaml: BM25 is free, vector and hybrid embed the questions (<$0.001)
uv run python -m evals.compare results/a.jsonl results/b.jsonl   # intervals and paired test
uv run python -m evals --answers                         # plus generated answers
docker compose down
```

`RETRIEVER=bm25|vector|hybrid` (or `--retriever`) selects the backend; run `rag index`
again after switching it or the chunk size. Eval output goes to `results/` (gitignored):
a `.jsonl` per run and a `.md` showing answers next to the expected ones. `results/` keeps the
latest run of each configuration (retriever, chunk settings, top-k); earlier ones move to
`results/archive/<retriever>/<chunking>/`, and runs against a stale index to `archive/stale/`.

BM25 retrieval and its evaluation need no API key. `rag ask`, and indexing, searching or
evaluating with the vector or hybrid backend, call OpenAI. Every results file starts with a
`metadata` line (settings, dataset hash, git commit, whether the index matches the settings),
and the run warns when the index looks stale. With `--answers`, code also checks refusals
and citations, records latency and the passages the model saw, and notes the prompt version
(`src/rag/prompts/`). Without the downloaded filings, the tests that
need them skip themselves.

## Configuration

Settings are environment variables, optionally in `.env` (see `.env.example`). They are
validated at startup: a bad value (`TOP_K=0`, a half-set price pair, a missing dataset)
stops the command with one readable line. The API key is a secret and never appears in
logs or `repr`.

## Prompt versioning

Prompts are versioned files (`src/rag/prompts/answer_v1.md`), selected with
`ANSWER_PROMPT_VERSION`. A published version is never edited: a change is a new file. This is
used because:

- a prompt changes behaviour as much as code does, so every result must name the prompt that
  produced it (each answer run records the version and a SHA-256 of the text);
- two versions can be run and compared side by side without checking out older commits;
- the version is readable in a results folder name, where a commit id or hash is not;
- an accidental edit fails a test instead of silently changing what `v1` means.

Git still holds the history. The trade-off is a little more code and one file per change; for
a prompt that never needs comparing, keeping it in the code would be enough.

## Layout

```
src/rag/         the application package
  config.py        validated settings
  prompts/         versioned prompt files
  chunking.py      structure-aware chunking
  retrieval/       Retriever protocol + bm25, vector, hybrid implementations
  embeddings.py    OpenAI embeddings with batching
  generate.py      prompt, OpenAI call, citation check
  cli.py           the `rag` command
evals/           metrics, the runner and run comparison (development tooling, not shipped)
tests/           unit tests; contract tests that run every retriever against one spec
tools/sec_10k/   fetch, extract, draft questions with an LLM, build and verify the golden set
data/sec-10k/    manifest, golden Q&A set, how the questions were made, how to get the filings
docs/            evaluation and design notes
```

## Development

```bash
uv run pytest -m "not integration"   # unit tests, a few seconds
docker compose up -d --wait && uv run pytest -m integration   # backend contract tests
uv run pytest --external             # also call the real OpenAI API (cents; key in .env)
uv run ruff check . && uv run ruff format --check .
uv run mypy                          # strict
```

CI (`.github/workflows/ci.yml`) runs lint, types and the unit tests, then the contract
tests against Elasticsearch and Postgres started with `docker compose`. Tests that need
the filings skip themselves in CI, because the documents are not redistributed.

## Security notes

- Document text is untrusted input to the model. The prompt says the passages are data, not
  instructions, restricts answers to the numbered passages, and citations are validated in
  code (a citation to a passage that does not exist is detected). This mitigation has **not**
  been tested against a document written to manipulate the model.
- SQL identifiers are restricted to a safe pattern and values are bound parameters.
- Services bind to `127.0.0.1`, and the dev credentials in `docker-compose.yml` are for
  local use only. Elasticsearch runs without security locally; do not expose it.
- `store=False` on OpenAI calls, so document content is not retained by the provider.

## Design and limitations

[docs/design.md](docs/design.md) covers the chunking and prompting choices, and the known
limitations: heuristic heading detection, table headers lost in extraction, a golden set
made by language models and not expert-reviewed, no held-out split, hand-graded answers, no
LLM judge, untuned fusion weights.

## License

[MIT](LICENSE). The SEC filings used for evaluation are not part of this repository and are not
covered by this licence.
