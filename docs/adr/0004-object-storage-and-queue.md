# 0004. S3-compatible storage, SQS-style queue, separate worker

Status: proposed (2026-12-31)

## Context
Processing an upload (extract, chunk, embed, store) takes seconds for a filing: extraction of
Apple's 10-K took 0.3 s, and about 460 chunks need a few batched embedding calls. **The
workload alone does not need a queue.** The reasons for building one are to keep the API
responsive and retry-safe, and to learn the mechanics (at-least-once delivery, visibility
timeout, dead-letter queue, idempotent handlers) that Phases 3 to 5 reuse.

## Decision
- The API validates the upload, stores the raw file in object storage under its SHA-256, writes a
  `documents` row with status `pending`, and sends `{document_id}` to a queue. It returns 202.
- A worker (same image, different command) receives the message, downloads the file, extracts,
  chunks, embeds, stores, then sets `ready`, or `failed` with a reason.
- Storage and queue are used through `boto3` (S3 and SQS APIs). Locally: MinIO and ElasticMQ in
  Docker Compose. In v0.7.x the same code points at real S3 and SQS.
- Delivery is at least once. The handler is idempotent: it first deletes any chunks of that
  document, so a redelivery produces the same result. After 3 failed receives a message moves to
  a dead-letter queue and the document is marked `failed`.
- The message holds an id, never content, so the queue carries nothing sensitive.

## Consequences
- Two more containers and one more process to run and test; the compose file grows.
- A crash between "stored" and "marked ready" is recovered by redelivery. A worker killed
  mid-way is covered by a test.
- MinIO and ElasticMQ differ from AWS in details (permissions, FIFO and long-polling behaviour);
  v0.7.x re-tests against the real services and records the differences.

## Alternatives
- FastAPI `BackgroundTasks`: enough for the load, no new infrastructure; a crash loses queued work.
- A Postgres table with `SELECT ... FOR UPDATE SKIP LOCKED`: one fewer service and easy to reason
  about; teaches less and does not map to AWS.
- Redis with a task library: another runtime, no mapping to the planned AWS deployment.
