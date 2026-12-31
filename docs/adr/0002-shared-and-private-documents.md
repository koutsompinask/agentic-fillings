# 0002. Shared public filings and private uploads

Status: proposed (2026-12-31)

## Context
The ten filings are public and every baseline depends on them. Uploads belong to a user. With
several users, one user's documents must never be retrievable by another (threat model LLM02,
"high in 0.5"). A prompt instruction cannot enforce that, and filtering after retrieval would
leak through ranking effects and wasted slots.

## Decision
Every document and chunk has a nullable `owner_id`. `NULL` means shared (the ten filings).
Both retrievers apply `owner_id IS NULL OR owner_id = :user` inside their own query: in the
SQL `WHERE` for pgvector and as a filter clause in Elasticsearch. The re-ranker and the model
only ever see chunks that passed it. A retriever called without a user searches shared
documents only (the CLI and the regression check keep working unchanged). `GET` on another
user's document returns 404, not 403.

## Consequences
- The owner column and a filter field are added to both indexes. Existing 4,580 chunks are
  backfilled with `NULL` without re-embedding (re-embedding would cost about $0.025 and
  invalidate the baselines).
- The isolation test is a release gate: user B asks about content that exists only in A's
  document, and A's chunk must not appear in B's retrieved ids.
- Per-company search and hybrid fusion take the filter as a parameter, so no retriever can
  forget it.
- Not covered: a user cannot share a document with another user; that is a later feature.

## Alternatives
- One index or schema per user: strong isolation, but cost and operations grow with users.
- Post-filter after retrieval: leaks through ranking and returns fewer than k results.
