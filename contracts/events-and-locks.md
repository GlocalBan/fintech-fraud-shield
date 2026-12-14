# Events and locks v1.0

| Redpanda topic | Key | Value |
| --- | --- | --- |
| `transactions.raw` | `card_uid` | Event ID, event timestamp and validated score request |
| `transactions.scored` | `card_uid` | Event ID, transaction ID, model version, schema hash and score result |
| `transactions.dlq` | Original partition key | Event ID, source topic, partition, offset and sanitized error code |

Publish committed scoring events through a transactional outbox. Consumers deduplicate by event ID before acknowledging. Keep payment credentials and secrets out of every topic.

- Uniquely constrain the scoring idempotency key and external transaction ID. Replay the stored result for the same request and key. Return 409 for key reuse with different input or an external ID reused under a different key. Commit the transaction, prediction, review case and outbox record together. Enforce at most one review case per transaction.
- Each concurrent task owns its AsyncSession. Catch a recoverable integrity failure outside its SAVEPOINT before querying again. Check the review case's expected version and increment it in the same UPDATE.
- Serialize per-card scoring where needed for feature parity. Advance Redis history only for committed transactions. One Lua call deduplicates by transaction ID, maintains event-time indexes and updates expiry atomically. Co-locate script keys in the same Redis hash slot. Respect the feature contract's half-open windows. Recover missed updates from the outbox and require a current projection before scoring.
- Serialize model promotion with a PostgreSQL transaction-scoped advisory lock and retire the incumbent before promoting a replacement. Enforce these constraints independently of the lock.

```sql
CREATE UNIQUE INDEX model_one_champion ON model_versions (state) WHERE state = 'CHAMPION';
CREATE UNIQUE INDEX model_one_challenger ON model_versions (state) WHERE state = 'CHALLENGER';
```

Provision the audit login with CONNECT and explicit SELECT on approved relations only. It must own no objects, inherit no write roles, have no schema CREATE or database TEMP privileges, and have no EXECUTE grants on write-capable routines. Set its default transactions to read only in addition to restricting grants. Use `psql -X -v ON_ERROR_STOP=1` and `EXPLAIN (ANALYZE, BUFFERS)` to record query plans inside a read-only transaction. Keep audit credentials under the user's profile.
