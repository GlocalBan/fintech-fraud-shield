# ADR-008 · Single-TX scoring, slim workers and secure defaults

**Status** Implemented in PR-16. The [release decision](../../../backend/app/ml/release.json) stays on HOLD.

## Durability and recovery

PostgreSQL commits the transaction, prediction, optional case and outbox in TX1 with synchronous commit and the card advisory lock. After the idempotent Redis projection, HTTP enqueues the outbox primary key (`transaction_id`) without waiting. Per worker, at most 4,096 pending acknowledgements are buffered. A timer wakes every 50 ms or at 100 entries. A single UNNEST statement locks distinct UUIDs in order, as does relay completion. SIGTERM drains the queue.

The projected flag can lag the Redis write. Overflow or a process crash leaves the row available to the repair path on the next matching request. A Redis receipt prevents a second increment while retained. An unprojected cold key can stay pending without further traffic. Publication has a separate ACK cursor. Relay pacing defaults to 500 events/s per process, so a backlog takes longer to clear. The test suite forces queue overflow, duplicate recovery and concurrent relay completion on PostgreSQL and Redis.

## Freshness and overload

Migration 0007 allocates epochs under the model lock in the same transaction as the admin mutation. Redis Lua compares epochs without converting 64-bit integers to doubles, expires the value after 30 seconds and returns it with the existing velocity read. The PostgreSQL history read checks the committed epoch even when publication fails. Deploy the migration before switching writers. Retire old writers together to avoid legacy unconditional token writes.

Gradient2 uses per-process limits of 16, 32 and 64 and a separate 85% DB pool threshold. An overloaded scorer returns 503 with `Retry-After: 1`. Clients should retry with the same idempotency key. Persistent connections can distribute load unevenly across workers.

## Control plane and tracing

[OpenAPI 1.1.0](../../../contracts/openapi.yaml) declares header authentication on both Rules operations and model promotion and rollback. Startup requires a non-placeholder secret by default. Local opt-out requires `FRAUD_REQUIRE_ADMIN_TOKEN=false` with no configured token. A valid token does not override the release gate.

The HTTP span preserves valid W3C version 00 trace IDs. TX1 stores the validated span, the relay sends a Kafka header, and the consumer logs it after offset commit. Retries keep the original outbox span. The event body, partition key and deduplication identity stay unchanged.

The worker copies CPython, required shared libraries and a locked worker environment from Python 3.12 slim into a scratch stage. The smaller image has no shell or package manager. Rebuild and run both entrypoints when changing native dependencies. At c=50 the mean commit fell from 26.504 to 11.504 ms and cleanup from 30.726 to 14.001 ms. Batches averaged 15 rows per update. The worker measured 119,535,279 bytes, down from 432,523,413. The [performance report](../../03-performance/latency-benchmark-report.md) records measured budgets and phase timings.
