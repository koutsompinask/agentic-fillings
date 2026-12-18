# Design notes

## Design choices

| Choice | Why |
|---|---|
| Chunks of up to 250 words, whole lines | Lines are paragraphs or table rows; never cut one mid-row. |
| A chunk ends early at a heading (once it has 80 words), no overlap there | One chunk, one topic. A new topic does not need the previous one repeated. |
| 40-word overlap only when a chunk ends because it is full | Keeps a fact that spans a mid-section boundary whole. |
| Each chunk labelled with the heading of its first *new* line | Section numbers were lost in extraction; the heading is the citation. |
| `english` analyzer | Stemming matches "reports" to "report". |
| Headings get no extra search weight | Tried `section^2` on an earlier test set: it hurt. Not re-measured on the filings. |
| Passages numbered `[1]..[5]`; the reply is structured (`answerable`, `answer`, `citations`) | Refusals and citations are fields to check, not prose to parse. A citation to a passage that does not exist is detected in code. The shape is guaranteed, the truth is not. |
| `store=False` on the OpenAI call | Don't keep document content on the provider's side. |
| Timeouts and retries on both clients | Hung calls fail fast; rate limits and 5xx are retried with backoff. |

## Known limitations

- Heading detection is a heuristic (at most 10 words, mostly capitalised, not a table row,
  no URL, no final punctuation). A heading it misses leaves the chunk labelled with an
  earlier, possibly unrelated one.
- Sections under 80 words are merged into the next chunk, so a chunk can contain
  several headings; it is labelled by the first.
- Evidence strings are exact text; a rewrite of the documents or extractor means re-checking
  them (`tests/test_golden_set.py` fails if one no longer sits inside a chunk).
- Table rows lose their column headers in extraction, so some answers depend on a header the
  retriever never sees.
- The golden set was made by language models and not expert-reviewed. At 100 retrievable
  questions a 95% interval is about +-9 points, and there is no held-out split.
- RRF `k=60` and the 20 candidates per retriever are untuned defaults.
- Code checks refusals and citations, not correctness. Correctness has been labelled for only
  30 answers of one run, by Claude; there is no LLM-as-judge yet.
