# 0006. Synchronous SQLAlchemy and routes

Status: proposed (2026-12-31)

## Context
FastAPI supports sync and async handlers. The code that does the work (the OpenAI client,
Elasticsearch client, pgvector retriever, evaluation harness) is synchronous and tested that way.
Most of a request's time is waiting for the model.

## Decision
Use synchronous SQLAlchemy sessions (one per request through a dependency) and plain `def`
routes, which FastAPI runs in its thread pool. The worker is a plain synchronous loop. No async
anywhere in 0.5.

## Consequences
- The existing retrievers, `answer()` and `Budget` are reused unchanged.
- Concurrency is limited by the thread pool (default 40 threads); enough for a demo, and a
  limit to state in the README.
- Streaming answers would need async or a threaded generator; not in scope.
- Moving to async later means async clients for OpenAI, Elasticsearch and Postgres, so it is a
  deliberate project, not a switch.

## Alternatives
- Async routes with `asyncpg` and async clients: better for many concurrent waits, but forces a
  rewrite or `run_in_executor` wrappers around synchronous code, with more ways to block the
  event loop by mistake. Worth doing only as a chosen practice exercise.
