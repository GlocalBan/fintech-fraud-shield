# ADR-007 · Projected Champion, configuration cache and rolling model selection

**Accepted for PR-14 / v2.2.0** · Model decision **HOLD_MODEL_PROMOTION**

## v2.2.1 · Control-plane authorization

PR-15 retains this model pairing. The [shared guard](../../../backend/app/api/routes.py) checks `X-Admin-Token` on `GET /v1/rules`, `PUT /v1/rules/{rule_id}` and the promote and rollback operations under `/v1/models/{version}`. With a configured token, missing credentials return 401. Empty, duplicate or incorrect values return 403. The guard runs before a rule read, transaction or cache invalidation. See the [regression tests](../../../tests/test_serving.py).

[Release Compose](../../../infra/docker-compose.release.yml) requires a token at startup. Outside that configuration, `require_admin_token` defaults to false and `admin_token=None` allows local access. The frozen [OpenAPI v1.0](../../../contracts/openapi.yaml) omits the Rules 401 and 403 responses.

## Context

The [feature contract](../../../contracts/feature-contract.json) describes 16 columns. The lowest-loss model uses the original 12. The earlier evaluation stack measured throughput with a different model from the recommended Champion. The release must exercise the actual decision pair, preserve the 16-column event contract and keep model and rule changes visible across workers.

## Decision

### One input, two verified models

The [registry](../../../backend/app/ml/serving.py) checks the files in both private runtime directories against [release.json](../../../backend/app/ml/release.json), verifies the selection digest and release rule, and requires compatible categorical encodings. It creates one ordered input and uses the following bindings.

| Role | Version in the measured service | Model input | Computation |
| --- | --- | --- | --- |
| Active | `v1.2.0-DualONNX-c0743ae9a25e7975` | 16 → 12 | LightGBM / XGBoost 60/40, 1D |
| Asynchronous shadow | `v2.2.0-TriONNX-db0dd5c7e34f99fc` | 16 → 16 | LightGBM / XGBoost / TabResNet 40/40/20, Smooth |

[FeatureProjectionAdapter](../../../backend/app/ml/portable.py) uses contracted names. Identity requires `0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140`. The allowed legacy hash is `fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07`. An unknown hash or missing input fails closed. The externally visible schema, persisted prediction vector and event schema stay at v2.0. The [integration test](../../../tests/test_final_v22.py) checks object identity before projection, both probabilities, the stored vector and both version IDs. Validation projection error was exactly zero.

### Configuration follows committed PostgreSQL state

The [cache](../../../backend/app/services/config_cache.py) hashes sorted live role, version and xmin tuples, then appends a colon and the digest of enabled rules sorted by ID. PostgreSQL owns the revision. Redis carries the token at `fraud:config:token`. A resettable counter could accidentally match a pre-restart value.

1. The admin path commits first, publishes via SET, then checks PostgreSQL again for overlapping updates. The local cache lock serializes refreshes within a worker.
2. The [read Lua script](../../../backend/app/feature_store/sliding_window.lua) returns the token with velocity data. A matching worker entry is reusable for up to five seconds from the start of its read. There is no separate token round trip on a hit.
3. A missing or mismatched token requires a database refresh. SETNX can restore a lost key without overwriting another writer. If an obsolete key is still present, SETNX cannot replace it. A mismatch continues to cost reads. When the breaker is open the service can read PostgreSQL directly.
4. The five-second TTL belongs to each worker. The Redis key has no `EX`. If publication fails after commit, a worker may reuse a matching stale entry until its local deadline. It then reloads from PostgreSQL even if Redis still holds the old token. The two systems have no common atomic commit. The [cross-worker drill](../../../tests/test_release_v22.py) observed the new rule and role on the next calls after successful publication. Six requests succeeded after FLUSHDB and SCRIPT FLUSH and restored the same DB revision.

### Transaction and concurrency boundaries

```text
Lua read + card lease + token -> committed history check -> inference and policy
-> TX1 claim + card lock + prediction + optional case + outbox -> COMMIT
-> Lua projection -> TX2 projected marker -> asynchronous shadow
```

Each task owns its SQL session. A card-specific Redis lease covers the speculative read through projection. It expires after 30 s. A busy caller waits up to about 10 s and the service rejects a leased request at 25 s before entering TX1. Compare the owner before releasing. A lease limits overlap during ordinary operation. PostgreSQL uniqueness and the outbox remain the durability boundary through Redis outages and process stalls.

The earlier four SQL calls were claim with advisory lock, history plus configuration, prediction/case/outbox and projection marker. The [warm path](../../../backend/app/services/scoring_service.py) now uses a short history SELECT, one data-modifying CTE and one projected marker UPDATE. The CTE takes `pg_advisory_xact_lock(4061, hashtext(card_uid))` on a successful insert. No device or email lock is needed. A duplicate uses the stored fingerprint under SAVEPOINT, with a 409 on conflict. Missing projection, saturated history, cold configuration and retries can require more work. Redis I/O, inference and attribution take place outside the SQL transaction. Publication after broker ACK remains independent of projection.

The measured hit used three SQL statements, two EVALSHA calls and one card advisory lock. All 24 unrelated cards sharing an email group and device completed. Twenty identical submissions yielded one transaction, prediction, case, outbox row and Redis increment. Twenty competing case updates yielded one success and 19 conflicts. See the [profiling report](../../03-performance/latency-benchmark-report.md) for the cost of commit, session cleanup and scheduling at different loads.

### Selection and feedback

Train every model on each fold's past, leave a 72-hour embargo at each cut and minimize mean loss plus half its population standard deviation. Freeze the winner before Holdout. The [candidate](../../04-ml-reports/model-card.md) passed seven component gates but lost USD 7,948.196 versus the incumbent. A better aggregate high-amount bias was insufficient to promote it. Keep mSPRT separate. [Realized calibration](../../04-ml-reports/drift-report.md) is a diagnostic on observed outcomes. Never infer a negative settlement from a blocked authorization.

## Rollout and rollback

Supply both verified artifact directories outside Git. Use a separate database and Redis instance for rehearsal. Startup serializes model seeding on an empty registry. A pre-existing unknown artifact URI fails closed. Do not assume an earlier evaluation database will automatically switch models. No schema migration is included.

The Redis prefix changes from `{velocity}:` to `{fraud:config:token}:` so script keys share a cluster slot with the plain token key. Old projected rows do not populate the new prefix. Before cutover, provision matching state and verify event-time history, queue state and model IDs. A cold namespace can undercount prior events. Retain the previous stack and corresponding state until verification. Roll back the application, paired artifacts, registry and feature history together, accounting for intervening committed traffic. A role switch alone cannot reverse a namespace change.
