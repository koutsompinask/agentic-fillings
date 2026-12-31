# 0005. Idempotent upload by content hash

Status: proposed (2026-12-31)

## Context
Users re-upload the same file, clients retry, and the queue delivers at least once. Without a rule,
each of these creates duplicate documents, duplicate chunks and a second embedding bill.

## Decision
The key is `(owner_id, sha256 of the raw bytes)`, unique in the database. Uploading a file that
already exists for that owner returns the existing document (200 with its current status), and
does not enqueue again unless its status is `failed`, in which case it is re-enqueued. Object
storage keys use the same hash. The worker is idempotent by itself (see 0004), so two messages
for one document are harmless.

## Consequences
- Re-uploading a changed file is a new document; versions are not modelled.
- The hash is of bytes, not meaning: the same filing saved in two encodings is two documents.
- Two users uploading the same bytes get two private documents; sharing storage across owners is
  not worth the isolation risk.
- A race between two simultaneous uploads is settled by the unique constraint: the loser reads
  the winner's row.

## Alternatives
- Hash of extracted text: catches more duplicates but needs extraction before the API can answer.
- No deduplication: simplest, costs money and clutters the document list.
