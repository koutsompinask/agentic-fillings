# agentic-fillings

Question answering over SEC 10-K annual reports, built in stages.

Analysts, auditors and investors look for answers scattered across hundreds of pages of
text and tables: *What were total net sales? How many people does the company employ? How
does one company's capital spending compare with another's?* The goal of this project is a
reliable, observable, deployed system that finds the passage, answers only from it, shows
the source, and says so when the filings do not contain the answer. The final shape
includes a workflow assistant with human approval; it is not a chatbot.

**Where it stands:** version 0.4.0, "safety and one tool". On ten 10-K filings it retrieves the
relevant passages, asks an LLM to answer **only from them**, cites the passage numbers, and
refuses when the passages do not say. Retrieval and answers are both measured, the answers
with an LLM judge that was itself checked against labels; version 0.3 added a held-out
split, table-aware chunks, per-company search, a re-ranker and a regression check; version 0.4
added a [threat model](docs/threat-model.md), a prompt-injection test set, a per-run cost
ceiling and one tool (a calculator, measured and left off). Later
versions are planned, not built; see the [roadmap](#roadmap).

```
                    ┌─ BM25 (Elasticsearch) ───┐
question ─► retriever ─ vector (pgvector)      ├─► top-5 chunks ─► prompt with [1]..[5] ─► OpenAI ─► answer + citations
                    └─ hybrid (RRF of both) ───┘
```

## Roadmap

The project grows in versions. Each ends with something runnable and measured, so progress
is evidence, not claims. Scope can change when the evaluation says so.

| Version | Focus | Status |
|---|---|---|
| 0.1 Retrieval foundation | Chunking, BM25 / vector / hybrid retrievers behind one protocol, golden Q&A set, retrieval evaluation, cited answers | **Done** |
| 0.2 Measured answers | Structured answers, versioned prompts, code checks, LLM judge for correctness and groundedness | **Done** |
| 0.3 Better retrieval | Held-out split, table-aware chunking, re-ranking if failures call for it, multi-company questions, a regression check | **Done** |
| 0.4 Safety and one tool | Prompt-injection tests, failure and cost limits, one function call for arithmetic | **Done** |
| 0.5 Document service | FastAPI API, upload and ingestion, PostgreSQL persistence, authentication, traceable answers | Planned |
| 0.6 Workflow assistant | Filing tasks as a deterministic-first workflow with limited tools, persisted state, human approval and an audit trail | Planned |
| 0.7 Deployment and operations | Cloud deployment with infrastructure as code, CI/CD, secrets, backups, monitoring, cost controls | Planned |
| 0.8 Integration | Fitting the capability into a conventional business backend, where requirements justify it | Planned |

## Results

Ten 10-K filings (770,000 words), 312 questions: 297 answerable from the filings and 15 they
do not answer. Top 5 chunks, 250-word chunks with table headers and units carried, `gpt-6-luna`
for answers, re-ranking and judging. All figures are from one run on 2026-12-28 with the
defaults (hybrid retrieval, one search per named company, LLM re-ranker, about $0.36 in
total: answers $0.07, re-ranking $0.23, judge $0.06). The development / held-out split and
the experiments behind each step are in [docs/evaluation.md](docs/evaluation.md).

### Answers

| Question type | Correct | Grounded (of those answered) | Refused |
|---|---|---|---|
| Lookup | 176/186 | 181/184 | 2 |
| Table | 64/67 | 66/66 | 1 |
| Multi-document | 15/17 | 16/16 | 1 |
| Reasoning | 23/27 | 26/27 | 0 |
| Unanswerable | 14/15 | 0/1 | 14 |
| **Total** | **292/312 = 94% (90-96)** | **289/294 = 98% (96-99)** | 18 |

Of the 20 wrong answers, 10 are retrieval misses and 10 are generation errors (misreading,
arithmetic, a different figure than the one expected, and one unanswerable question answered).
Five answers are ungrounded (`s077`, `s087`, `s101`, `s127`, `s254`).

**How much to trust the judge.** On 39 labelled answers, 17 of them made wrong on purpose,
it agreed on *correct* in 39 and on *grounded* in 38. The labels were made by a language
model, not a human; the judge prompt was written after seeing them; and the same model
answers and judges. Read the agreement as a check that the judge can spot planted errors,
not as human validation.

**Scope of these numbers.** The test data is AI-written on purpose: this project exists to
practise building and evaluating a retrieval system, not typing demo data. 205 of the 312
questions were written by Claude after the retrieval problems were known and go unread by a
human, and no finance expert has reviewed the set. The 107 oldest questions were used while the
system was built, and the rest were split into development and held-out parts only on
2026-12-28. The figures are a measured state of this system on this set, not a general accuracy.

### Retrieval

A question counts only if every evidence string needed to answer it is inside the 5
retrieved chunks. All 297 answerable questions; 95% confidence intervals in brackets.

| Retriever | Hit@5 | MRR |
|---|---|---|
| BM25 | 164/297 = 55% (50-61) | 0.43 |
| Vector (`text-embedding-3-small`) | 239/297 = 80% (76-85) | 0.68 |
| Hybrid (reciprocal rank fusion) | 242/297 = 81% (77-85) | 0.65 |
| Hybrid + one search per named company | 250/297 = 84% (80-88) | 0.66 |
| Hybrid + per-company + LLM re-ranker (the default) | 275/297 = 93% (89-95) | 0.86 |

- Finding the right filing is solved (document-level hit 100% with vector, hybrid and the
  default); finding the right passage inside it was the problem.
- Each step was kept only after it improved the development questions and then held out
  questions that were not used for tuning: the document title and section embedded with each
  chunk (vector 63% to 82% on development), carried table headers and units (small, not
  significant), one search per company for `multi_doc` (10/17 against 2/17), and the
  re-ranker (hit@5 174 to 192 of 206 on development, 76 to 83 of 91 on held-out). Fusion
  tuning found a gain on development that did not appear on held-out and was not kept.
- The re-ranker adds a second paid model call from the same model that answers, about
  $0.0008 and 1.5 seconds per question, and it fell back to the plain order in 12 of 330 calls.

## Safety

The threat model ([docs/threat-model.md](docs/threat-model.md)) lists every place untrusted text
enters (passages, the question, the re-ranker prompt, the model's calculator expression), the
worst case at each, and what is not stopped. Measured in 0.4:

- **Prompt injection.** 25 hand-written attacks against the answer step and the re-ranker, each
  decided by code: 23 of 24 resisted (one not decided), and the true answer was still given in
  all 18 cases that needed one. The failure repeats a forged figure while flagging it as
  conflicting. It is a smoke test with one model and one run each, written by the same assistant
  that wrote the defences, not a guarantee. `uv run python -m evals.safety` shows the plan for
  free; `--run` spends under a cent.
- **Cost and failures.** `MAX_RUN_COST_USD` stops a run before the next paid call and keeps the
  rows already paid for; `MAX_QUESTION_CHARS` caps the input; timeouts, rate limits and
  malformed replies become error rows and the run goes on (tested with a scripted fake client).
  The vector table records its embedding model and refuses a different one.
- **The one tool.** `calculate(expression)` is an AST evaluator with no `eval`, one tool round,
  no loop. On 101 table and reasoning questions it changed no verdict (87 correct before, 86
  after, 0 gained, 1 lost that was judge noise), because most generation errors were not
  arithmetic. It stays off (`CALCULATOR=false`); details in
  [docs/evaluation.md](docs/evaluation.md#experiment-7-the-calculator-tool-2026-12-30-no-gain-option-kept-default-off).

Not covered: a convincing false passage, forged passage structure, an injected answer judged by
the same model, rendering model text as markdown, and several users (all arrive with 0.5).

## Known limitations

**Units in tables.** A table often states its unit ("in millions") once, at the top. Later
chunks of the same table now get the nearest unit statement and the table's header lines put
on top of them (since 0.3), which fixed the labelled case `s044` ("3,751 million shares").
It is a heuristic: the nearest unit above is not always the right one, and a sentence in
prose that holds a bare number (`s077`) gets no unit. Check the scale of a figure against
the filing before relying on it.

**Scope of the evidence.** By design, a language model drafted the golden set and a language
model reviewed it; no finance expert has. 205 of its 312 questions were written after the
retrieval problems were known. The held-out part is small (91 answerable questions, only 5
about several companies), and the headline figures above include the development questions used
to choose the settings. Method and caveats are in [docs/evaluation.md](docs/evaluation.md); how
the questions were made is in [data/sec-10k/README.md](data/sec-10k/README.md).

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
uv run python -m evals --split development              # only the questions to tune on (or held_out; default all)
uv run python -m evals --answers                         # plus generated answers
uv run python -m evals.judge_report run results/eval-<stamp>.jsonl   # judge them (costs tokens)
uv run python -m evals.judge_report labels               # check the judge against the labels
uv run python -m evals.regression                     # free check: held-out BM25 hit@5 must not drop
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
(`src/rag/prompts/`). The judge writes a `.jsonl` and a readable `.md` to `results/judge/`,
with its reasons for each verdict; `JUDGE_MODEL` selects the model. Without the downloaded
filings, the tests that need them skip themselves.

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
  generate.py      prompt, OpenAI call, citation check, the optional calculator round
  budget.py        per-run cost ceiling
  calculator.py    the one tool: safe arithmetic evaluator
  cli.py           the `rag` command
evals/           metrics, the runner, run comparison and the judge (development tooling, not shipped)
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

[docs/design.md](docs/design.md) covers the chunking and prompting choices and their
limits, such as heuristic heading detection and unit carrying. How the system is measured is in
[docs/evaluation.md](docs/evaluation.md).

## License

[MIT](LICENSE). The SEC filings used for evaluation are not part of this repository and are not
covered by this licence.
