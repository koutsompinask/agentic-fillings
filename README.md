# agentic-etendering

AI-assisted analysis of public procurement tenders, built in stages.

Bidders on a public tender have to find answers scattered across a request for tender, a
response form, requirements, a draft contract and spreadsheets: *When is the deadline? How
long must a bid stay valid? Can a company with EUR 180k turnover still bid?* The goal of
this project is a reliable, observable, deployed system that helps with that work. The
final shape includes a workflow assistant with human approval; it is not a chatbot.

**Where it stands:** stage 1, the retrieval foundation, is done and measured. It retrieves
the relevant passages, asks an LLM to answer **only from them**, cites the passage numbers,
and says so when the documents do not contain the answer. Later stages are planned, not
built; see the [roadmap](#roadmap).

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
| 2. Document service | FastAPI API, document upload and ingestion, PostgreSQL persistence, authentication, stored citations and traces, evaluation in CI | Planned |
| 3. Workflow assistant | Tender tasks (for example extracting requirements into a compliance checklist) as a deterministic-first workflow with limited tools, persisted state, human approval before consequential steps, audit trail, and its own evaluation set. Agentic behaviour only where it earns its place | Planned |
| 4. Deployment and operations | Cloud deployment with infrastructure as code, CI/CD, secrets handling, backups, monitoring, cost controls | Planned |
| 5. Integration | Fitting the AI capability into a conventional business backend, with service boundaries only where requirements justify them | Planned |

## Stage 1 results

Evaluated on one real tender (Foyle Ferry, Donegal County Council) with 15 answerable
questions, top 5 chunks. A question counts only if every evidence string needed to
answer it is inside the retrieved chunks.

| Retriever | 250-word chunks | 120-word chunks |
|---|---|---|
| BM25 | 8/15, MRR 0.43 | 9/15, MRR 0.57 |
| Vector (`text-embedding-3-small`) | 11/15, MRR 0.61 | **11/15, MRR 0.77** |
| Hybrid (reciprocal rank fusion) | 11/15, MRR 0.59 | 11/15, MRR 0.69 |

- Vector search fixes the vocabulary mismatches that sink BM25 ("bidders" vs "tenderers",
  "deadline" vs "Closing Date for Tender Submissions").
- With vector retrieval and 120-word chunks the model answered 15 of 16 questions
  (not refused) for about $0.002 per full run.
- Hybrid did **not** beat vector alone here. It is a hedge against one retriever failing
  outright, which this small set cannot show.
- When retrieval found the evidence the answers were correct, and the misses came out as
  refusals or hedges, not invented facts. The bottleneck is search, not the prompt.

These are 15 questions on one tender, hand-graded: one question is 6.7 points, so read
them as a case study. Method, per-question analysis and caveats are in
[docs/evaluation.md](docs/evaluation.md).

## Setup

Needs Docker and [uv](https://docs.astral.sh/uv/). The tender documents are **not
bundled**: they belong to the contracting authority and I could not find reuse terms.

```bash
# 1. download the tender pack and extract its text: see data/foyle-ferry-2026/README.md
#    (the README lists SHA-256 hashes of the files the results were produced with)
cp .env.example .env              # add OPENAI_API_KEY; set a monthly limit in the OpenAI dashboard
docker compose up -d --wait       # Elasticsearch 9.5 and PostgreSQL 18 with pgvector
uv sync
uv run rag index                  # chunk the text, build the index for the chosen retriever
```

## Use

```bash
uv run rag search "What insurance cover is required?"    # retrieval only, free
uv run rag ask "What insurance cover is required?"       # cited answer, costs tokens
uv run rag ask --retriever vector "How long must a tender remain valid?"
uv run python -m evals                                   # retrieval metrics on qa.yaml, free
uv run python -m evals --answers                         # plus generated answers
docker compose down
```

`RETRIEVER=bm25|vector|hybrid` (or `--retriever`) selects the backend; run `rag index`
again after switching it or the chunk size. Eval output goes to `results/` (gitignored):
a `.jsonl` per run and a `.md` showing answers next to the expected ones.

Retrieval and evaluation need no API key. Only `rag ask` and indexing or searching with the
vector backend call OpenAI. Without the tender pack, the tests that need it skip themselves.

## Configuration

Settings are environment variables, optionally in `.env` (see `.env.example`). They are
validated at startup: a bad value (`TOP_K=0`, a half-set price pair, a missing dataset)
stops the command with one readable line. The API key is a secret and never appears in
logs or `repr`.

## Layout

```
src/rag/         the application package
  config.py        validated settings
  chunking.py      structure-aware chunking
  retrieval/       Retriever protocol + bm25, vector, hybrid implementations
  embeddings.py    OpenAI embeddings with batching
  generate.py      prompt, OpenAI call, citation check
  cli.py           the `rag` command
evals/           metrics and the runner (development tooling, not shipped)
tests/           unit tests; contract tests that run every retriever against one spec
tools/           dataset scripts (TED notice search, document text extraction)
data/            dataset manifest, golden Q&A set, how to get the documents
docs/            evaluation and design notes
```

## Development

```bash
uv run pytest -m "not integration"   # 61 unit tests, under a second
docker compose up -d --wait && uv run pytest -m integration   # backend contract tests
uv run pytest --external             # also call the real OpenAI API (cents; key in .env)
uv run ruff check . && uv run ruff format --check .
uv run mypy                          # strict
```

CI (`.github/workflows/ci.yml`) runs lint, types and the unit tests, then the contract
tests against Elasticsearch and Postgres started with `docker compose`. Tests that need
the tender documents skip themselves in CI, because the documents are not redistributed.

## Security notes

- Tender text is untrusted input to the model. The prompt says the passages are data, not
  instructions, restricts answers to the numbered passages, and citations are validated in
  code (a citation to a passage that does not exist is detected). This mitigation has **not**
  been tested against a document written to manipulate the model.
- SQL identifiers are restricted to a safe pattern and values are bound parameters.
- Services bind to `127.0.0.1`, and the dev credentials in `docker-compose.yml` are for
  local use only. Elasticsearch runs without security locally; do not expose it.
- `store=False` on OpenAI calls, so tender content is not retained by the provider.

## Design and limitations

[docs/design.md](docs/design.md) covers the chunking and prompting choices, and the known
limitations: heuristic heading detection, a small golden set, hand-graded answers, no
LLM judge, untuned fusion weights.

## License

[MIT](LICENSE). The tender documents used for evaluation are not part of this repository and
are not covered by this licence.
