# Evaluation

How well retrieval finds the passages needed to answer questions about ten SEC 10-K
filings, measured on a golden set of 107 questions (`data/sec-10k/qa.yaml`). The set was
drafted by a language model, reviewed and extended by Claude, and verified by code; nobody
with finance expertise has reviewed it (see [data/sec-10k/README.md](../data/sec-10k/README.md)).
Every number here comes from `uv run python -m evals`.

**Read these numbers as a case study, not a benchmark.** Ten filings, 100 retrievable
questions: at n=100 a 95% interval is about +-9 points. Single runs, and the set was looked
at while it was built, so tuning on it would overfit.

**Metric.** A question is a *hit* only if every `evidence` string for it (short exact
quotes from the filings) appears in some retrieved chunk, so the passages needed to
answer were actually found. MRR is the mean reciprocal rank of the chunk that completes
the evidence. Document-level hit (did any retrieved chunk come from the right filing) is
printed next to it for comparison.

## 1. Retriever x chunk size (2026-12-17)

Ten 10-K filings, 100 retrievable questions (79 drafted by a model and reviewed, 21
hand-written; 7 more questions are unanswerable and not scored here). Provenance and
known issues are in [data/sec-10k/README.md](../data/sec-10k/README.md). Top 5, chunk-level
hit as defined above (every evidence string inside the 5 retrieved chunks). 250-word chunks:
4,580 chunks; 120-word chunks (overlap 20, minimum 40): 9,367. Confidence intervals are
95% Wilson intervals; p-values come from an exact paired McNemar test
(`uv run python -m evals.compare run-a.jsonl run-b.jsonl`).

| | 250-word chunks | 120-word chunks |
|---|---|---|
| **BM25** | 64/100 (54-73%), MRR 0.52 | 54/100 (44-63%), MRR 0.41 |
| **Vector** | 73/100 (64-81%), MRR 0.61 | 57/100, MRR 0.43 (old golden set) |
| **Hybrid** (RRF) | **84/100 (76-90%), MRR 0.65** | 59/100, MRR 0.48 (old golden set) |

**Read these numbers with care.** The golden set was corrected on 2026-12-18 after labelling
answers from a hybrid run: two expected answers were wrong, and for six questions a second
statement of the same fact now counts. Before the correction the 250-word results were 59, 70
and 78 (hybrid vs vector p=0.10). Those six were chosen *because hybrid answered them correctly
while scoring a miss*, so the correction favours hybrid by construction: hybrid gained 6, the
others 2. On 2026-12-28 all questions were audited without looking at retriever results and
17 more facts accept a second statement (`data/sec-10k/README.md`). The 250-word figures in the
table were re-measured after that audit (before it: 61, 72 and 84). The audit was done without
looking at retriever results, so it does not favour any retriever; the six facts from 2026-12-18
still do, so the hybrid-vs-vector gap (p=0.007) needs a held-out check. Vector and hybrid at
120 words have not been re-run. **The analysis below was written on the earlier figures; where
it quotes counts, the 250-word ones are before the audit.**

Document-level hit (did any retrieved chunk come from the right filing) is 96-100% in every
cell: finding the right company is solved; finding the right passage inside it is the work.

What the numbers say:

- **At 250 words, hybrid > vector > BM25.** Hybrid vs BM25 is clear (hybrid alone hit 20
  questions, BM25 alone 1, p<0.001). Vector vs BM25 (19 vs 10, p=0.14) is not proven at n=100; hybrid vs vector
  (13 vs 2, p=0.007) is clearer.
- **Smaller chunks hurt.** Every retriever loses
  points at 120 words; the loss is significant for vector (22 vs 9, p=0.03) and hybrid
  (23 vs 4, p<0.001), not for BM25 (14 vs 8, p=0.29). Table rows are the casualty: vector
  finds 25 of 29 table questions at 250 words and 16 at 120. Three confounds, none
  measured separately: top 5 of 120-word chunks is half the text of top 5 of 250-word
  chunks; three questions (s060, s076, s077) have evidence that no 120-word chunk holds
  whole, so they cannot hit (3 points at most); and the golden set was written against 250-word
  chunks. Do not read this as "250 is optimal": 400 words was not tried.
- **At 120 words the three retrievers are indistinguishable** (all p>0.2): the ranking
  between retrievers depends on the chunk size.
- **Generated questions are easier than everyday ones.** Hybrid at 250 words finds 69 of
  79 generated questions (87%) and 15 of 21 hand-written ones (71%); BM25 finds 54 (68%) and 10 (48%). The drafting model
  copies the filing's wording, which favours keyword search.
- **Multi-document questions fail by construction.** `multi_doc` is 0-1 of 5 everywhere:
  the metric needs 2-4 evidence strings from two filings all inside 5 chunks. Treat this as
  a finding about the retrieval design (one query, one list), not a defect of the metric.
- **Not tuned and not held out.** RRF `k=60` and 20 candidates are defaults, and the set was
  looked at while it was built. Any tuning needs a held-out split first. At n=100 a 95%
  interval is about +-9 points.

Cost: the 120-word index took 1.1M embedding tokens (about $0.025); the 250-word one cost
$0.022.

Generation is measured in section 2.

### Baseline on the development / held-out split (2026-12-28)

Measured before any v0.3.0 change, 250-word chunks, top 5, with
`uv run python -m evals --split development|held_out` (split rules: `evals/split.py`). Tune on
development; use held-out only to decide whether a finished change stays. The golden set grew
from 100 to 279 retrievable questions the same day (187 hand-written, see
`data/sec-10k/README.md`), so these figures replace the first baseline below.

| | Development (192) | Held-out (87) |
|---|---|---|
| **BM25** | 114/192 = 59% (52-66), MRR 0.45 | 49/87 = 56% (46-66), MRR 0.46 |
| **Vector** | 121/192 = 63% (56-70), MRR 0.52 | 60/87 = 69% (59-78), MRR 0.54 |
| **Hybrid** | **142/192 = 74% (67-80), MRR 0.57** | **65/87 = 75% (65-83), MRR 0.57** |

Paired tests, only-first vs only-second: hybrid vs BM25 31 vs 3 on development (p<0.001) and
18 vs 2 on held-out (p<0.001); hybrid vs vector 26 vs 5 (p<0.001) and 6 vs 1 (p=0.125); vector
vs BM25 30 vs 23 (p=0.41) and 16 vs 5 (p=0.027). Hybrid is first and BM25 last on both parts;
whether vector beats BM25 differs between them, so that gap is not established. Hit@5 by type
(development / held-out): lookup hybrid 103/129 and 45/57, table hybrid 23/32 and 15/17,
reasoning 14/19 and 5/8, `multi_doc` 2/12 and 0/5. Everyday-wording prose questions are harder
than the first 100 (hybrid 84% fell to 74-75%), and `multi_doc` fails everywhere.

First baseline (100 questions, 69 development / 31 held-out): BM25 68% / 55%, vector 74% / 71%,
hybrid 86% / 81%.

### Experiment 1: embed the document title and section with each chunk (2026-12-28, kept)

v0.3.0 failure analysis of the 9 table questions hybrid missed on development showed that
several chunks never say which company they belong to (`Total (1) | 3,940 | ...`), and the
vector retriever embedded only the chunk text, while BM25 already indexed title and section. The
change (`embedding_text()` in `src/rag/retrieval/vector.py`, setting `EMBED_CONTEXT`) puts
`<document title> | <section>` in front of each chunk before embedding. Questions are embedded as
they are. Same chunks, same 250-word settings, re-indexed once (about $0.025).

| hit@5 | Development (192) | Held-out (87) |
|---|---|---|
| Vector, plain | 121 = 63% | 60 = 69% |
| **Vector, with context** | **157 = 82% (76-87), MRR 0.69** | **73 = 84% (75-90), MRR 0.71** |
| Hybrid, plain | 142 = 74% | 65 = 75% |
| **Hybrid, with context** | **154 = 80% (74-85), MRR 0.66** | **73 = 84% (75-90), MRR 0.72** |

Paired tests, only-with-context vs only-plain: vector 40 vs 4 (development, p<0.001) and 13 vs 0
(held-out, p<0.001); hybrid 14 vs 2 (p=0.004) and 8 vs 0 (p=0.008). Document-level hit is
100% for vector and hybrid on both parts. Hybrid with context vs vector with context: 12 vs 9
(p=0.66) on development and 3 vs 3 on held-out, so **hybrid no longer beats vector**: its earlier
lead came largely from BM25 already seeing the company. Held-out was used once, to decide to
keep the change. `multi_doc` is unchanged (1/12 and 0/5). Kept as the default; the plain index is
`EMBED_CONTEXT=false` with its own `VECTOR_TABLE`. Next: re-test hybrid against vector and tune
RRF on development only, then table-aware chunking on top of this.

### Experiment 2: rank fusion settings (2026-12-28, small change kept, gain not shown to transfer)

After experiment 1, hybrid (80% / 84%) did not beat vector alone (82% / 84%). A sweep of 125
fusion settings on development (`uv run python -m evals.fusion_sweep`; candidate depth 5-50, RRF
`k` 5-200, vector weight 1-5, from cached rankings) found two plateaus: equal weights with
fewer candidates (depth 5-10: 160-162 of 192; the old depth 20 gives 154) and a vector weight
of 1.5-2 with `k`=5 (164-165). Two choices were fixed before looking at held-out: A = depth 10,
equal weights, and B = weight 2, `k` 5, depth 30, with the rule "B only if it beats A by 4 or
more there". Held-out (87): vector alone 73, old hybrid 73, **A 72**, B 74. A vs old hybrid 1 vs
2; B vs A 3 vs 1. So B did not clear the bar, and **the development gain of A over the old
hybrid (162 vs 154) did not appear on held-out**. Applied: `HYBRID_CANDIDATES` default 10
(a config change, no new parameter), because it is simpler and no worse. Not shown: that
hybrid beats vector alone; on both parts it ties. Fusion is a dead end for now; the remaining
misses are mostly `multi_doc` (2/12 and 0/5) and prose. Weighted fusion is only in the sweep
tool, not in the app.

### Header-dependent questions: the baseline for table-aware chunking (2026-12-28)

322 table-like chunks have no header line at all (most in JPMorgan and ExxonMobil): the years, units or column names are in the previous chunk. Eighteen questions (`s295`-`s312`, hand-written by Claude, 14 development / 4 held-out) ask for a value whose year or column is only in that header: prior-year balance sheet rows, one segment's column in a multi-column table, a row with a note-reference column in front (ExxonMobil). They joined the golden set (312 questions, 297 retrievable) and the split by the usual hash rule, so the earlier baselines moved: hit@5 development / held-out is now vector 163/206 (79%) / 75/91 (82%), hybrid 168/206 (82%) / 74/91 (81%).

Answer baseline on development (hybrid, 18 questions = these 14 plus the four answers flagged earlier: s023, s043, s044, s077; $0.004 answers + $0.004 judge): **14/18 correct, 10/14 grounded, 4 refused** (the evidence chunk was not retrieved for any of the four, s299, s306, s308, s310). Nothing the judge found wrong was a wrong number; the four ungrounded answers are exactly the header problem: s302 (the passage does not label the year columns), s307 (it does not name the Asia column), s043 and s077 (the passage does not say "millions"). The four answers flagged earlier as wrong on units or years (s023, s043, s044, s077) are now correct: embedding the section changed which chunks are retrieved. So the case for table-aware chunking is now **retrieval of the header-less chunks (8 of 18 missed) and groundedness (4 of 14)**, not wrong numbers. Judge the chunker on those two, on the full development number, then on held-out once; drop it if neither improves.

### Experiment 3: carry table headers into chunks (2026-12-28, no reliable gain; option kept, default off)

`CHUNK_CARRY_HEADERS` puts the header line(s) of a table at the top of each chunk that starts inside it (578 of 4,580 chunks change; ids and counts do not). Separate indexes (`chunks_hdr`), re-embedded once (about $0.025).

| hit@5 | Plain | Carried headers |
|---|---|---|
| BM25 development (206) | 116 (table 18/46) | 117 (table 21/46) |
| Vector development | 163 (table 32/46) | 167 (table 37/46) |
| Hybrid development | 168 (table 32/46) | 168 (table 34/46) |
| Vector held-out (91) | 75 | 75 |
| Hybrid held-out (91) | 74 | 73 |

Paired on development: vector 5 vs 1 questions (p=0.22), hybrid 2 vs 2. Held-out showed no gain. **Retrieval: no reliable improvement.**

Answers and judge on the 18 development questions (hybrid; before vs after): correct 14 -> 17, refused 4 -> 0 (the header-less chunks are now retrieved), grounded 10 of 14 answered -> 14 of 18. The year and column groundedness failures (s302, s307) are fixed. The four remaining ungrounded answers (s023, s044, s312, s306) are missing units ("millions" is not in any chunk the model cited) or a wrong row (s306), which a header line cannot fix when the unit is stated elsewhere in the filing. This 18-question set was written to expose the header problem, so its gain is the best case; it is small and not tested for significance.

Decision: keep the code as an option, leave it off by default, and do not claim a retrieval gain. Next candidates for the units problem: carry the unit statement of the section into the chunk, or tell the model the table scale in the prompt.

### Experiment 4: carry the unit statement into table chunks (2026-12-28, groundedness gain, option kept)

The remaining ungrounded answers of experiment 3 lacked the unit ("millions"), which sits 9-36 lines above the table. `CHUNK_CARRY_UNITS` (on top of carried headers) puts `Unit stated earlier in this filing: (in millions)` at the top of a chunk with at least 3 numeric table rows and no unit of its own: the nearest parenthetical above it, ignoring share, barrel, cubic-feet and daily units (so "(Shares in millions)" never replaces the dollar unit). 514 of 4,580 chunks change. Separate indexes (`chunks_unit`), about $0.025.

Retrieval is unchanged, as expected, not significantly different from headers alone: development hit@5 BM25 117, vector 165 (headers only: 167), hybrid 167 (168), so no held-out check was needed. Answers and judge, the same 18 development questions (hybrid):

| | Plain | Headers | Headers + units |
|---|---|---|---|
| Correct | 14 | 17 | 17 |
| Refused | 4 | 0 | 0 |
| Grounded (of 18) | 10 of 14 answered | 14 | **16** |

s023, s044, s312 are now grounded. The two left are s077 (a sentence in prose, so by design no unit is added) and s306 (the model cited the wrong row). A caveat for later: the unit is "the nearest above", not always the right one, and a wrong one would make an answer look grounded in an unsupported unit; no case was seen in these 18, and the full-set effect on correctness is untested (the golden set has mostly dollar tables). Decision: keep as an option, default off; whether to switch both options on by default and re-index is a decision for after the `multi_doc` work, with one full answer run on development.

### Experiments 3 and 4 on the full development answer run (2026-12-28)

All 215 development questions, hybrid, answers and judge (about $0.17 for both runs). Plain chunks vs carried headers and units:

| | Plain | Headers + units |
|---|---|---|
| Correct | 184/215 | 186/215 |
| Grounded (of those answered) | 178/184 | 182/187 |
| Wrong because of generation | 4 (s043, s181, s236, s307) | 1 (s181) |
| Table questions correct | 36/46 | 42/46 |
| Lookup / reasoning / multi_doc correct | 118+17+4 | 114+17+4 |
| Not grounded | 6 | 5 |

Paired on correctness: 3 questions only with the options, 2 only without (p=1.0); on grounding 5 vs 3 (p=0.73). **Not a significant difference over the whole set**; the gain is in table questions (+6, four of them the header questions written to show it), the lookup number moved down by 4 (s173 and s188 are the two answers that only the plain run got right; their causes are not units). No wrong unit or year was found in any answer. Judge caveat: one earlier judge pass cost $0.028 for nothing because it was run without the carry settings and (correctly) refused 47 answers whose chunks had changed; the judge must run with the same chunk settings as the answer run.

Held-out, once, the same comparison (91 questions, hybrid, about $0.075 for both): plain 81/97 correct (97 = 91 plus the 6 unanswerable counted by the judge), headers + units **83/97**; grounded 81 of 82 vs 83 of 83; wrong because of generation 3 (s056, s253, s268) vs 2 (s253, s268); table questions 18/21 vs 19/21; retrieval hit@5 74/91 vs 75/91. The direction is the same as on development and the size is just as small: **taken together (development + held-out) 269 vs 265 correct of 312, no significant difference, no harm seen, fewer generation errors (7 vs 3)**.

**Decision (2026-12-28): both options are now the default** (`CHUNK_CARRY_HEADERS=true`, `CHUNK_CARRY_UNITS=true`); the main Elasticsearch index and `chunks` table hold the carried version (4,580 chunks; development hit@5 BM25 117, vector 165, hybrid 167; held-out hybrid 75/91). The gain is small and not significant overall (269 vs 265 of 312 answers correct, 3 vs 7 generation errors), so the reason is consistency across both parts and no harm seen, not a proven improvement. Carried lines are added on top of the 250-word limit, so a table chunk can be longer by up to about 40 words. The plain chunks are `CHUNK_CARRY_HEADERS=false CHUNK_CARRY_UNITS=false` with their own `ES_INDEX` and `VECTOR_TABLE`.

### Experiment 5: one search per company for multi-company questions (2026-12-28, kept as option)

`PER_COMPANY_SEARCH` (`src/rag/retrieval/per_company.py`, plain code, no model call, no re-index): companies named in the question are found from the document titles ("Coca-Cola", "ExxonMobil", "JPMorgan Chase" ...); the question is searched once per company with the other names removed; each company gets the usual k chunks and the lists are interleaved (up to 2k chunks for two companies, at most four companies). A question naming fewer than two companies is untouched.

First attempt, same total of 5 chunks split between the companies: hybrid `multi_doc` 2/12 -> 4/12 on development. Budget check (plain search with the same total number of chunks): at 10 chunks plain search finds 4/12, per-company 9/12, so the gain is not just more chunks. Chosen design: k per company.

| hit@5 per company (`multi_doc`, whole split) | Plain | Per company |
|---|---|---|
| Hybrid, development | 2/12 (167/206) | **9/12 (174/206)** |
| Vector, development | 2/12 (165/206) | 6/12 (169/206) |
| Hybrid, held-out (once) | 0/5 (75/91) | 1/5 (76/91) |
| Vector, held-out | 0/5 (74/91) | 2/5 (76/91) |

Every gain in the totals is a `multi_doc` question; no other type changed. The remaining development misses (s097, s099, s100 need four or two facts each from the income statement and the right year; s284 two different phrasings of net zero) are single-company retrieval misses, not a multi-company problem. Held-out has only 5 such questions, so it confirms the direction, not the size. The cost is a longer prompt for multi-company questions only (two companies: 10 passages).

Answers and judge on the 12 development `multi_doc` questions (hybrid, $0.015 for both runs): plain search **4/12 correct, 6 refused** ("the documents do not say"); per-company search **9/12 correct, 12/12 grounded, none refused**. The three wrong answers: s100 (retrieval: the model used a rounded JPMorgan figure and got 28.156 instead of 28.204 billion), s099 (27.4% against the expected 27.3%, because the model used consolidated net income, not the figure attributable to shareowners) and s285 (the model said "neither" where the expected answer counts Walmart's $6.6 billion of short-term borrowings). All three are reading and arithmetic errors, not a multi-company failure; the 10 passages did not confuse the model.

**Decision (2026-12-28): `PER_COMPANY_SEARCH` is now the default.** Held-out evidence is thin (5 questions), so the reason is the development result, the answer check, and no cost for other questions, not a proven size. `PER_COMPANY_SEARCH=false` gives plain search.

### Experiment 6: LLM re-ranker (2026-12-28, kept, default on)

The near-miss analysis (hybrid, development, 206 questions) found hit at depth 5/10/20/50 = 165/174/192/203 (the 165 counts the interleaved multi-company list as one ranking): the right passage was in the top 20 for 27 of the 41 misses. `RERANK=true` (`src/rag/retrieval/rerank.py`, prompt `rerank_v1.md`): the retriever returns its top 20; one structured call to `gpt-6-luna` sees the question and the 20 numbered passages (with their header and unit lines) and returns the numbers of the best 5, best first; invalid numbers are dropped and an API error or an unusable reply falls back to the retriever's order and is counted. Rule fixed beforehand: keep only if it adds at least 8 hits at 5 on development (the free `TOP_K=10` gain is 9), then one held-out check.

| Development, hybrid | Hit@5 | MRR | multi_doc | table | lookup |
|---|---|---|---|---|---|
| Per-company, no re-ranker | 174/206 | 0.64 | 9/12 | 35/46 | 114/129 |
| **With the re-ranker** | **192/206** | **0.85** | 10/12 | 42/46 | 123/129 |

19 questions only with it, 1 only without (s099; p<0.001). 228 calls (multi-company questions need one per company), 8 fell back to the retriever's order, 1.45M input and 26k output tokens: **$0.158 for the 206 questions (about $0.0008 per question), roughly 1.5 s added per call.** Still missed (14): s040, s085, s087, s099, s117, s120, s121, s124, s131, s166, s188, s270, s284, s297. The same model decides relevance here and answers later, so the answer run below is the real check.

Held-out, once: hit@5 **83/91** (76 without), MRR 0.89, `multi_doc` 3/5 (1/5 without); 102 calls, 6 fell back, $0.069. The direction and the rule hold (+7 against +18 on development). The development answer run used the same re-ranker: hit@5 190/206 (192 in the first run: the model's choices vary slightly from run to run), 3 answerable questions refused, 9/9 unanswerable refused, answers $0.050, re-ranking $0.158.

Answers and judge, development, hybrid with the re-ranker (215 questions; judge $0.041): **203/215 correct (94%)** against 186/215 (87%) before the re-ranker and per-company search combined, and 182 of the earlier 187 answered grounded against **200 of 203** now. Refusals 28 -> 12 (9 unanswerable correctly refused, 3 answerable). By type: lookup 121/129, multi_doc 11/12, reasoning 17/19, table 45/46, unanswerable 9/9. Paired on correctness: 19 questions only after, 2 only before (s207, s236), p=0.0002. Wrong because of retrieval 8 (s040, s085, s087, s117, s121, s131, s166, s270), because of generation 4 (s181, s207, s236, s285); not grounded: s077 (prose, no unit), s087, s236. This run mixes three changes since the earlier 186/215 (per-company search, the re-ranker, and run-to-run variation), so it shows the pipeline is better, not what the re-ranker alone adds; the retrieval numbers above are the clean test of the re-ranker.

**Decision (2026-12-28): `RERANK` is now the default**, because both parts improved (hit@5 174 -> 192 development, 76 -> 83 held-out), answers improved, and the cost is about $0.001 and 1.5 s per question. Without `OPENAI_API_KEY` it is skipped with a logged warning, so the free retrieval-only eval still runs (and is archived as its own configuration, without `-rerank`). `RERANK=false` gives the plain pipeline. It adds a second paid model call, from the same model that answers, to the retrieval path: it is an operating cost and a point of failure for Phase 4 (6-8 fallbacks per 230 calls were seen).

### Regression check (2026-12-28)

`uv run python -m evals.regression` runs BM25 over the held-out questions (91 retrievable; free, no API key, deterministic for an index) and compares the hit@5 with `data/sec-10k/regression.yaml`: recorded 47/91 under the final chunk settings, per-company search, top 5 and the current golden-set, split and document hashes. Exit 0 same or better, 1 worse (names the newly missed questions), 2 when the baseline was recorded under other conditions or the index is stale. It sees chunking, dataset, golden-set and index changes; it does **not** see the vector side, the re-ranker or answers, so a change there still needs the full eval. `--update` records a new baseline and is committed with the change that caused it.

### v0.3.0 full re-baseline (2026-12-28)

One run on all 312 questions with the shipped defaults (hybrid, one search per company, LLM re-ranker, carried headers and units, 250-word chunks, top 5): answers $0.072, re-ranking $0.227 (330 calls, 12 fell back), judge $0.060.

| Retriever (all 297 answerable) | Hit@5 | MRR | multi_doc |
|---|---|---|---|
| BM25 | 164 = 55% | 0.43 | 1/17 |
| Vector | 239 = 80% | 0.68 | 1/17 |
| Hybrid | 242 = 81% | 0.65 | 2/17 |
| Hybrid + per-company | 250 = 84% | 0.66 | 10/17 |
| **+ re-ranker (default)** | **275 = 93% (89-95)** | **0.86** | 13/17 |

Document-level hit is 100% for everything but BM25 (285/297). By type with the default: lookup 179/186, table 60/67, reasoning 23/27, multi_doc 13/17.

Answers and judge: **292/312 correct (94%, 90-96)**, 289/294 of the answered grounded. Lookup 176/186, table 64/67, multi_doc 15/17, reasoning 23/27, unanswerable 14/15 refused (s101 was answered), 18 refusals in all (14 correct, 4 of answerable questions). Wrong because of retrieval 10 (s040, s085, s117, s121, s130, s131, s136, s166, s270, s303); because of generation 10 (s055, s056, s101, s128, s181, s213, s215, s236, s253, s285). Not grounded: s077, s087, s101, s127, s254. These figures include the development questions that were used to choose the settings, so they are optimistic for new questions; the held-out parts alone (hit@5 83/91 with the re-ranker) are the cleaner estimate of retrieval, and the 187 questions written by Claude have not been read by a human.

### Experiment 7: the calculator tool (2026-12-30, no gain, option kept, default off)

**Question.** Do the arithmetic and figure-choice slips among the 10 generation errors of the
full run disappear when the model may call `calculate` (one tool round, `rag/calculator.py`)?

**Setup.** 101 questions: all 94 `table` and `reasoning` questions plus the 9 generation-error
questions (`s101` is the unanswerable one). Shipped defaults plus `CALCULATOR=true`: hybrid,
per-company search, re-ranker, `gpt-6-luna`. Compared by question id with the full re-baseline
of 2026-12-28. About $0.13 in total (answers $0.03, re-ranking $0.09, judge $0.02).

**Result.**

| | Baseline | With calculator | Gained / lost | p |
|---|---|---|---|---|
| Correct, all 101 | 87 | 86 | 0 / 1 | 1.0 |
| Correct, the 19 where the model called the tool | 14 | 14 | 0 / 0 | 1.0 |
| Correct, the 82 where it did not | 73 | 72 | 0 / 1 | 1.0 |
| Grounded (of 100 judged in both) | 99 | 97 | | |

- The model used the tool on 19 of 101 questions, nearly all growth rates and differences, and
  computed them correctly. It had already been getting those right: all 19 kept their verdict.
- Of the 9 generation errors, 2 (`s128`, `s181`) called the tool and were still judged wrong
  with correct arithmetic, so the cause is elsewhere (which figures were used, or how the
  question was read; not diagnosed). The other 7 never called it. **The generation errors
  were not mainly arithmetic**, which is what the plan assumed.
- The one loss (`s268`) and one grounding change (`s010`) are not the calculator: the answer
  text is essentially identical in both runs and only the judge's verdict differs. The judge
  is not deterministic, which sets a noise floor of about 1 to 2 per 100 questions: as large
  as any effect measured here.

**Bug found by the real run.** The first 19 tool rounds all failed with a 400:
`Unknown parameter: 'input[2].parsed_arguments'`. The SDK adds that field to a parsed function
call and the API rejects it when the item is sent back. The fake client had not reproduced it,
so 355 tests passed. Fixed by rebuilding the item from its documented fields; the fake now
carries the SDK-only fields and a test asserts they are dropped. The 19 were re-run (the
numbers above include them).

**Decision.** `CALCULATOR` stays `false`: no measured gain, an extra paid call on 19% of
questions, and a tool round that is one more place for injected text to act. The code, the
evaluator tests and the metadata stay as an option. A question is worth asking again only if a
set of arithmetic-heavy questions where the model fails without it exists; this set has none.

## 2. Answers and the judge (2026-12-21)

One answer run over all 107 questions (hybrid, 250-word chunks, `gpt-6-luna`, `answer_v1`),
judged by the same model with `judge_v1` (`uv run python -m evals.judge_report run ...`).
Cost: $0.023 for the answers, $0.015 for the judge.

Two verdicts per answer. *Correct*: it conveys the expected fact. *Grounded*: the cited
passages support every claim. Refusals are settled by code, not judged.

| | Correct | Grounded |
|---|---|---|
| Judge's verdicts | 90/107 | 81/85 |

All 7 unanswerable questions were refused. 15 answerable ones were refused, each because
retrieval missed the evidence. There were no invalid citations.

The four ungrounded rows were checked by hand, by a language model (other verdicts were not
checked). `s023` was failed wrongly: its figure is in millions, but the unit is in an earlier
chunk. `s043` and `s077` are flagged for the same missing unit, yet passed as correct, so the
judge is not consistent on this case.

**Judge against labels** (`evals.judge_report labels`, 39 answered rows):

| Rows | Verdict | Agreement | Bad answers caught | Good answers failed |
|---|---|---|---|---|
| Real (22) | correct | 22/22 | 2/2 | 0/20 |
| Real (22) | grounded | 21/22 | none to catch | 1/22 |
| Synthetic (17) | correct | 17/17 | 13/13 | 0/4 |
| Synthetic (17) | grounded | 17/17 | 17/17 | none to check |

The labels were made by Claude, not a human, the judge prompt was written after seeing them,
and the planted errors may be easier to spot than real ones. 15 of 15 caught is still
compatible with a true catch rate of about 80%.
