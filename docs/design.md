# Design notes

## Design choices

| Choice | Why |
|---|---|
| Chunks of up to 250 words, whole lines | Lines are paragraphs or table rows; never cut one mid-row. |
| A chunk ends early at a heading (once it has 80 words), no overlap there | One chunk, one topic. A new topic does not need the previous one repeated. |
| 40-word overlap only when a chunk ends because it is full | Keeps a fact that spans a mid-section boundary whole. |
| Each chunk labelled with the heading of its first *new* line | Section numbers were lost in extraction; the heading is the citation. |
| `english` analyzer | Stemming matches "reports" to "report". |
| Headings get no extra search weight | Tried `section^2`: it hurt (see [evaluation](evaluation.md)). |
| Passages numbered `[1]..[5]`; the reply is structured (`answerable`, `answer`, `citations`) | Refusals and citations are fields to check, not prose to parse. A citation to a passage that does not exist is detected in code. The shape is guaranteed, the truth is not. |
| `store=False` on the OpenAI call | Don't keep document content on the provider's side. |
| Timeouts and retries on both clients | Hung calls fail fast; rate limits and 5xx are retried with backoff. |

## Known limitations

- Heading detection is a heuristic (short, title-cased, no URL, no final punctuation).
  Contract clauses ("1.5.2Maintain...") are not recognised as headings, so they
  inherit the last real heading ("WHEREAS").
- Sections under 80 words are merged into the next chunk, so a chunk can contain
  several headings; it is labelled by the first.
- Evidence strings are exact text; a rewrite of the documents or extractor means re-checking
  them (`tests/test_golden_set.py` fails if one no longer sits inside a chunk).
- 15 questions is a small set: differences of one question are not conclusions.
- Answer quality is reviewed by hand; there is no LLM-as-judge yet.
