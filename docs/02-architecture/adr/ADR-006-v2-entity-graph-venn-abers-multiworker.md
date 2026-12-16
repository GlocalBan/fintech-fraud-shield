# ADR-006 · Entity history, predictive intervals and three scoring processes

**Status** · Historical v2.0.0 evaluation decision, `HOLD_MODEL_PROMOTION`. The locks and deployment instructions below describe that evaluation. PR-13 removed shared device and email locks. [ADR-007](ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) defines the projection and registry used by v2.2.1.

## Decision

Keep the v1.1 decision policy, HTTP response DTO and migrations 0001–0006 stable. Version the [feature contract](../../../contracts/feature-contract.json) because the inference vector changes. Its first 12 positions retain their meanings. The existing `device_tx_count_1h` stays in place and `distinct_cards_per_device_24h` resolves to `device_distinct_cards_24h`. Append exactly four integer counts.

| New column | Source | Distinct endpoint | Window |
| --- | --- | --- | --- |
| `distinct_devices_per_card_7d` | card | device | [t−604800 s, t) |
| `distinct_cards_per_email_24h` | email key | card | [t−86400 s, t) |
| `distinct_cards_per_device_1h` | device | card | [t−3600 s, t) |
| `distinct_email_keys_per_card_7d` | card | email key | [t−604800 s, t) |

IEEE-CIS uses a card proxy from card1 and addr1, and the hex SHA-256 of nonempty DeviceInfo bytes as the case-sensitive device ID. Clients must supply equivalent opaque IDs. The email key joins the space-trimmed, lowercased ASCII domain and decimal addr1 with a pipe. Redis uses its SHA-256. The key groups a domain within a region and can group unrelated people. Missing sources return zero and missing targets contribute nothing. ULB lacks these identifiers and remains a separate research benchmark.

## Retention, concurrency and recovery

DuckDB counts distinct endpoints using event time. Redis stores one edge per transaction. Keeping only the latest timestamp per distinct endpoint would lose an earlier valid visit when the same endpoint recurs exactly at t. Lua reads the half-open range with `ZRANGEBYSCORE` and deduplicates in memory. A raw `ZCARD` would include peers and repeated visits. One warm script call reads the history and queue price. One after commit inserts the edges, prunes by score and rank, sets expiry and records the receipt.

Each ZSET retains at most 500 edges. Once edges have been evicted, the set alone cannot prove an exact distinct count. The existing SQL recovery query also obtains window aggregates, used by scoring for saturated entities. Missing projections can require replay and oversized repairs fail closed. The two-call budget describes steady-state scoring. The cap bounds each history, while the total number of entities and receipts still depends on traffic and expiry. Tests cover [edge parity](../../../tests/test_entity_graph.py) and [committed history](../../../tests/test_graph_scoring.py).

Transaction-scoped advisory locks serialize shared card, device and email history in that order. A hot domain and region can contend even across unique cards. An independent startup advisory lock serializes registry initialization. Compose passes the worker count to Uvicorn and application settings. Three pools of 12 plus 12 overflow allow 72 connections. Startup rejects aggregate budgets above 80. Recalculate across containers before scaling horizontally.

## Calibration and deployment

Use chronological Train and embargoed Validation, then seal the [selection](../../../ml/src/evaluate_v2_0.py) before accessing Holdout. Compare constrained and unrestricted trees, neural blends and calibration choices. Precompute the two isotonic predictions with hypothetical labels 0 and 1. Runtime lookup uses binary search with separate tie conventions. For an IVAP winner, use `p1 / (1 - p0 + p1)` for policy v1.1. A policy APPROVE can become REVIEW when the amount is at least USD 500 and the width strictly exceeds the locked threshold. Explicit rules take precedence.

Both winners use 1D calibration. The prediction audit in `scoring_outbox.payload._policy` retains IVAP bounds and width for both new responses and idempotent replays. HTTP exposes `X-Fraud-Venn-Abers-P0`, `X-Fraud-Venn-Abers-P1` and `X-Fraud-Uncertainty-Width`. The histogram records widths. The top reasons in `fraud_predictions` keep their existing shape. The [model card](../../04-ml-reports/model-card.md) records the Validation candidates, the four amount bands and the paired comparison. The IEEE-CIS loss increase and both sequential lower bounds rule out promotion. Evaluate the new bundle on an isolated stack. Keep production on its matched v1.2 model, v1 schema and service version. A stale bundle fails readiness against v2. A rollback across schemas requires the matching application, feature state and registry.

## Metrics and image budget

The existing prometheus-client writes process files into a container-local tmpfs directory set before imports. Use a fresh registry with [MultiProcessCollector](https://prometheus.github.io/client_python/multiprocess/) on each scrape. Counters and histograms combine samples across workers. The breaker reports the largest live numeric state, and queue λ uses the most recent observation. Normal shutdown removes dead live-gauge files. Start each container with an empty metrics directory. Unexpected process death can leave stale gauge files until cleanup.

The scoring counter counts successful responses including replays. Use HTTP status metrics separately for errors. Keep training, drift and stream dependencies outside the backend. The FastAPI pin removes the transitive opentelemetry-api dependency. Review the serving tree and repeat the [image and latency checks](../../03-performance/latency-benchmark-report.md) on upgrades.
