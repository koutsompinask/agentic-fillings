# Evaluation

Sections 1 to 3 record the first dataset, one Irish public tender (Foyle Ferry), measured on
a golden set drafted by Claude and checked against the documents
(`data/foyle-ferry-2026/qa.yaml`: 16 questions, 15 answerable, 1 deliberately unanswerable;
it was not written by hand, as an earlier version of this file said). The project then moved
to SEC 10-K filings, which give a much larger and more discriminating set: see section 4.
Every number here comes from `uv run python -m evals` (add `--answers` for generation).

**Read these numbers as a case study, not a benchmark.** One tender, 15 retrievable
questions: one question is 6.7 points. Single runs, no confidence intervals, and
answers were graded by one person.

**Metric.** A question is a *hit* only if every `evidence` string for it (short exact
quotes from the documents) appears in some retrieved chunk, so the passages needed to
answer were actually found. MRR is the mean reciprocal rank of the chunk that completes
the evidence.

## 1. Retrieval baseline: BM25 (2026-12-15)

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
the same idea. Stemming cannot fix it; vector search is designed for it (see the comparison below).

What the earlier experiments taught:

- **Boosting the heading backfired.** With accurate headings, `section^2` pulled in chunks
  titled "Route risk assessment" or "Passenger Rights and Accessibility" above the ones
  that answered. Plain weight is used.
- **Structure-aware chunking fixed the citation labels** (34 of 52 Request-for-Tender
  chunks had a wrong or incomplete section before), not the ranking.

## 2. Generation baseline: BM25 (2026-12-15)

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
  needs a judge model, which is not built yet.
- **Citation spraying.** q05 and q11 cite three passages for one fact.
- **Golden answers can ask for more than the question.** q06 asks for weightings; the
  expected answer also lists marks and minimum scores. Keep expected answers to what the
  question needs.

## 3. Retriever x chunk size (2026-12-15)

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
  would overfit; a larger golden set comes first.
- **Caveats:** 15 questions, so one question is 6.7 points; 8 vs 9 is noise, 8 vs 11 is
  suggestive, and the MRR gap is the stronger signal. Top 5 of 120-word chunks gives the
  model half the text of top 5 of 250-word chunks, so "smaller chunks" and "less context"
  are confounded. Answers were counted as answered or refused, not graded for correctness
  by hand; q06 (Vector, 120) omits criteria A and E.

## 4. SEC 10-K filings: retriever x chunk size (2026-12-17)

Ten 10-K filings, 100 retrievable questions (79 drafted by a model and reviewed, 21
hand-written; 7 more questions are unanswerable and not scored here). Provenance and
known issues are in [data/sec-10k/README.md](../data/sec-10k/README.md). Top 5, chunk-level
hit as before (every evidence string inside the 5 retrieved chunks). 250-word chunks:
4,580 chunks; 120-word chunks (overlap 20, minimum 40): 9,367. Confidence intervals are
95% Wilson intervals; p-values come from an exact paired McNemar test
(`uv run python -m evals.compare run-a.jsonl run-b.jsonl`).

| | 250-word chunks | 120-word chunks |
|---|---|---|
| **BM25** | 59/100 (49-68%), MRR 0.48 | 53/100 (43-62%), MRR 0.40 |
| **Vector** | 70/100 (60-78%), MRR 0.53 | 57/100 (47-66%), MRR 0.43 |
| **Hybrid** (RRF) | **78/100 (69-85%), MRR 0.60** | 59/100 (49-68%), MRR 0.48 |

Document-level hit (did any retrieved chunk come from the right filing) is 96-100% in every
cell: finding the right company is solved; finding the right passage inside it is the work.

What the numbers say:

- **At 250 words, hybrid > vector > BM25.** Hybrid vs BM25 is clear (hybrid alone hit 20
  questions, BM25 alone 1, p<0.001). Vector vs BM25 (21 vs 10, p=0.07) and hybrid vs vector
  (13 vs 5, p=0.10) point the same way but are not proven at n=100. The 15-question tender
  set could not separate hybrid from vector; a larger corpus with 4,580 distractor chunks
  and more questions does.
- **Smaller chunks hurt here, the opposite of the tender result.** Every retriever loses
  points at 120 words; the loss is significant for vector (22 vs 9, p=0.03) and hybrid
  (23 vs 4, p<0.001), not for BM25 (14 vs 8, p=0.29). Table rows are the casualty: vector
  finds 25 of 29 table questions at 250 words and 16 at 120. Three confounds, none
  measured separately: top 5 of 120-word chunks is half the text of top 5 of 250-word
  chunks; three questions (s060, s076, s077) have evidence that no 120-word chunk holds
  whole, so they cannot hit (3 points at most); and the golden set was written against 250-word
  chunks. Do not read this as "250 is optimal": 400 words was not tried.
- **At 120 words the three retrievers are indistinguishable** (all p>0.2), which is a
  warning about the tender conclusion that smaller chunks help: that held on one tender
  with 15 questions.
- **Generated questions are easier than everyday ones.** Hybrid at 250 words finds 66 of
  79 generated questions (84%) and 12 of 21 hand-written ones (57%). The drafting model
  copies the filing's wording, which favours keyword search.
- **Multi-document questions fail by construction.** `multi_doc` is 0-1 of 5 everywhere:
  the metric needs 2-4 evidence strings from two filings all inside 5 chunks. Treat this as
  a finding about the retrieval design (one query, one list), not a defect of the metric.
- **Not tuned and not held out.** RRF `k=60` and 20 candidates are defaults, and the set was
  looked at while it was built. Any tuning needs a held-out split first. At n=100 a 95%
  interval is about +-9 points.

Cost: the 120-word index took 1.1M embedding tokens (about $0.025); the 250-word one cost
$0.022. Generation was not run on this dataset yet.
