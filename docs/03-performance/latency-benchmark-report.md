# Serving performance and release verification

## v3.0.0 release hardening · PR-18 · WAVE_17

**The release benchmark failed the zero-error gate in all three runs.** Admission returned 56 HTTP 503 responses in 450 timed attempts at c=50 (12.44%). At c=25 all 450 requests succeeded, with median goodput 8.87% below PR-16. The 313 successful RPS target and the throughput non-regression gate remain open.

### Disk-WAL on the default release configuration

Each invocation of `python scripts/benchmark_latency.py --mode container-disk-load --concurrency 25,50` created a fresh database and client. Each level used 20 warmups then 150 timed attempts. All 120 warmups succeeded. PostgreSQL used a named volume with ext2/ext3 WAL, `fsync=on` and `synchronous_commit=on`. Three workers each had a 12 + 12 pool with admission limits of 16 / 32 / 64 (minimum / initial / maximum). PR-16 ran c=1 and c=10 first, so its admission and pool history differed.

| c | Run | HTTP 200 | HTTP 503 | Total RPS | 200 RPS | All p95 (ms) | 200 p95 (ms) | Peak DB / 72 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 1 | 150 | 0 | 252.887 | 252.887 | 114.865 | 114.865 | 29 |
| 25 | 2 | 150 | 0 | 284.571 | 284.571 | 108.929 | 108.929 | 29 |
| 25 | 3 | 150 | 0 | 259.550 | 259.550 | 112.438 | 112.438 | 30 |
| 50 | 1 | 115 | 35 | 356.061 | 272.980 | 211.503 | 213.925 | 44 |
| 50 | 2 | 136 | 14 | 320.980 | 291.022 | 214.820 | 216.016 | 51 |
| 50 | 3 | 143 | 7 | 329.847 | 314.454 | 202.939 | 203.670 | 50 |

| c | PR-16 RPS | Median total RPS | Median 200 RPS | Δ 200 RPS | PR-16 p95 (ms) | Median all p95 (ms) | Median 200 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 284.828 | 259.550 | 259.550 | −8.87% | 106.305 | 112.438 | 112.438 |
| 50 | 281.782 | 329.847 | 291.022 | +3.28% | 229.104 | 211.503 | 213.925 |

Total RPS includes rejections. Goodput divides successful responses by the same wall time. Each median uses three per-run statistics. A 503 counts as admission shedding only with `Retry-After: 1`. All three commands returned exit 1. Including warmups, the runs persisted 305, 326 and 333 transactions. Every accepted request had a projection and a Shadow prediction. Counters across three workers matched. There were zero duplicate IDs or keys, degraded scores or other errors. These short bursts cannot isolate the cost of Chronon storage from changes in admission or projection.

A separate `--profile` run measured 150 and 135 successful requests at c=25 and c=50. Each had `write_scopes=1` and `tx2_ms=0.000`. The 15 admission rejections at c=50 caused exit 1 and contributed no phase timings. All 325 accepted transactions including warmups had projection and Shadow rows. This diagnostic run is excluded from the medians.

### Sequential latency and release checks

Host ASGI used `python scripts/benchmark_latency.py --mode asgi`, with 10 warmups followed by 100 timed requests per action per run. The maximum REVIEW p95 was **27.284 ms** against a 32 ms goal.

| Action | PR-16 maximum p95 (ms) | PR-18 p95 runs 1 / 2 / 3 (ms) |
| --- | ---: | --- |
| APPROVE | 19.812 | 23.849 / 25.265 / 24.608 |
| REVIEW | 26.511 | 27.073 / 26.763 / 27.284 |
| BLOCK | 27.150 | 25.858 / 28.565 / 28.273 |

The [release probe](../../scripts/verify_platform.py) used a disposable tmpfs stack. One card received 110 sequential loopback requests, all 200 with zero degradation. After 10 warmups p50 / p95 / p99 were 15.575 / 19.116 / 21.969 ms. The backlog test separately verifies the five inline repairs and seven background repairs.

For the overload drill alone, 33 slots per worker held 99 uploads. The 100 measured rejections all returned 503 with `Retry-After: 1`. Time to headers on preconnected sockets was 0.445 ms p50, 0.848 ms p95 and 1.038 ms max. The counter included 125 setup rejections for 225 total. All held uploads finished with 200.

The benchmark images measured 382,411,218 bytes for backend and 119,535,598 bytes for worker. After pytest rebuilt the worker, the final Compose build measured 382,411,208 and 119,535,588 bytes respectively. Its filesystem layers matched those present immediately before the rebuild. Distribution checks matched 32 backend and 10 worker packages, with zero forbidden modules. Both run under UID 10001 with read-only root filesystems and no bind mounts. Alembic reached 0009, rolled back to 0007 and upgraded to 0009 with legacy backfill. All three workers logged synchronous commit on. Four control-plane operations returned 401 / 403 / 200. The held Challenger returned 409. The HTTP trace matched the TX1 column, Kafka header and consumer log. Both legacy filters preserved the public fields on four rows. Chronon replay matched all 16 columns with zero maximum absolute difference. The [exploration drill](../02-architecture/adr/ADR-009-v3-bounded-exploration-7proxy-drift-and-chronon-parity.md) covered the 3% cohort, hard rules and the zero-rate switch.

## v3.0-systems · PR-16 · WAVE_14

### Disk-WAL throughput

Three independent runs of `python scripts/benchmark_latency.py --mode container-disk-load` used the v2.2.0 workload and the same 3 × (12 + 12) connection budget. Each level has 20 warmups and 150 measured requests. The named volume reported ext2/ext3 for WAL with fsync and synchronous commit on. v2.2.1 inherits the v2.2.0 latency baseline. RPS and p95 below are medians of three run statistics. Each batch ratio divides 450 projected rows by the sum of flushes across measured intervals. Scrapes and waits for acknowledgements occur outside the timers.

| c | v2.2 RPS | PR-16 RPS runs 1 / 2 / 3 | Median | Δ RPS | p95 runs 1 / 2 / 3 (ms) | Median p95 | Peak DB | Rows / UNNEST |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 57.790 | 75.726 / 73.961 / 75.256 | 75.256 | +30.22% | 15.994 / 16.100 / 15.649 | 15.994 | 5 | 450 / 105 = 4.29 |
| 10 | 219.302 | 216.321 / 197.838 / 251.611 | 216.321 | −1.36% | 53.643 / 58.589 / 44.533 | 53.643 | 16 | 450 / 59 = 7.63 |
| 25 | 267.336 | 288.295 / 268.810 / 284.828 | 284.828 | +6.54% | 99.337 / 113.196 / 106.305 | 106.305 | 29 | 450 / 43 = 10.47 |
| 50 | 257.496 | 281.782 / 258.141 / 298.941 | 281.782 | +9.43% | 229.104 / 256.488 / 208.835 | 229.104 | 52 | 450 / 30 = 15.00 |

All three runs recorded 680 unique transactions each, 680 projected, 680 shadow, zero duplicate keys or IDs and zero errors or degraded responses including warmups. Metrics matched the three workers. All used DualONNX v1.2.0 active and TriONNX v2.2.0 shadow. The **313 RPS target remains open**. The highest standard result was 298.941 RPS. At c=10 median throughput declined slightly. Three short local bursts do not establish sustained capacity.

### Connection retention experiment

A separate three-run check set `FRAUD_DB_POOL_SIZE=24` and `FRAUD_DB_MAX_OVERFLOW=0` in the benchmark process only. It retained up to 24 connections per worker within the same total capacity of 72. Workload, durability, model roles and admission thresholds were unchanged. Each run completed all 680 records with no errors, duplicates or degradation, and full projection and shadow counts.

| c | RPS runs 1 / 2 / 3 | Median RPS | Median p95 (ms) |
| ---: | --- | ---: | ---: |
| 1 | 69.924 / 70.226 / 73.342 | 70.226 | 17.318 |
| 10 | 205.968 / 212.763 / 244.757 | 212.763 | 52.252 |
| 25 | 289.084 / 299.770 / 331.694 | 299.770 | 93.715 |
| 50 | 310.823 / 321.343 / 307.226 | 310.823 | 205.763 |

This configuration exceeded 313 RPS once at each higher concurrency level. Both medians stayed below that target. Throughput at c=1 and c=10 fell relative to the default. Release settings remain 12 + 12.

### Phase timings

A separate `--mode container-disk-load --profile` run recorded one write scope per request, zero TX2 and 680/680 projections and shadow predictions. Values are means in ms. Cleanup is transaction exit less commit. Session close includes read sessions. Check-in times the pool return operation. Timers overlap. The 319.938 RPS diagnostic sample at c=50 is excluded from the standard median.

| c | Profile RPS | Commit | Cleanup | Session close | Pool check-in | TX2 | DB hold |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.932 | 3.3263 | 0.3057 | 0.4909 | 0.0100 | 0 | 8.0913 |
| 10 | 183.154 | 5.8586 | 3.3536 | 1.7204 | 0.0089 | 0 | 20.8921 |
| 25 | 241.239 | 8.5683 | 7.5411 | 3.6249 | 0.0314 | 0 | 36.6629 |
| 50 | 319.938 | 11.5037 | 14.0006 | 7.7543 | 1.0545 | 0 | 61.8252 |

### Sequential SLA and release probes

Each cell reports p95 in ms across 100 measured requests after 10 warmups, in run order. All 18 cells passed 40 ms. Host REVIEW peaked at **26.511 ms**, down 11.615 ms from 38.126 and below the 32 ms goal. Release HTTP recorded 990 matching primary and shadow scores and 990 projections.

| Mode | APPROVE | REVIEW | BLOCK |
| --- | --- | --- | --- |
| `--mode container` (3 workers) | 13.711 / 11.121 / 13.247 | 12.449 / 13.440 / 14.747 | 12.397 / 13.206 / 14.876 |
| `--mode asgi` | 18.518 / 19.812 / 18.937 | 21.291 / 26.511 / 20.200 | 20.690 / 27.150 / 20.291 |

The release build measured 382,386,479 bytes for backend and 119,535,279 for worker, both UID 10001. The separate worker build in pytest measured 119,535,128 bytes. Its root filesystem layers matched the Compose build. Both worker entrypoints ran read-only without the serving stack. See [ADR-008](../02-architecture/adr/ADR-008-v3-single-tx-slim-worker-and-secure-defaults.md) for recovery and rollout.

Run `python scripts/verify_platform.py` against the local images. The [probe](../../scripts/verify_platform.py) creates a new Compose project, migrates it, checks header authentication, observes one trace in HTTP, outbox, Kafka and the committed consumer log, and removes the project. It verified 401/403/200 for both Rules operations and both model transitions. The actual held shadow returned 409 with a valid token. Successful transitions used a disposable registry entry pointing at the active weights after scoring ended.

For the overload drill only, all three worker limits were fixed at 33. HTTP 100 Continue held 99 uploads before the body. The 100th client received 100/100 HTTP 503 responses with Retry-After 1 over preconnected loopback sockets. Time to response headers was 0.378 ms p50, 0.498 ms p95 and 0.643 ms max. Setup added 106 rejections from uneven socket assignment, giving 206 on the counter. All 99 admitted requests completed with 200 and there were zero HTTP 500s. This measures rejection at saturation with a controlled limit. The standard Disk-WAL runs exercise adaptive limits. Every probe reported zero remaining project containers, volumes and networks.

## v2.2.1 · PR-15 release smoke

The backend built for the authorization check measured **382,362,299 bytes**. All **172/172 tests** passed with zero warnings. Both Rules operations returned 401 for a missing header, 403 for empty, wrong or duplicate values and 200 with a valid token. A rejected PUT left the rule absent. An authorized PUT followed by GET returned the saved rule.

The hotfix preserved both runtime bundles, the serving dependencies and Dockerfiles. PR-15 did not repeat Disk-WAL or the sequential SLA measurements. The [release decision](../02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) remains `HOLD_MODEL_PROMOTION`.

## WAVE_12 · PR-14 · v2.2.0 measurements

## Disk-WAL with the release pair

The [release manifest](../../backend/app/ml/release.json) pins DualONNX v1.2.0 active and TriONNX v2.2.0 shadow. All 680 rows had this pair. The table compares service generations in requests/s. Earlier rows are historical measurements. v2.1 served the v2.0 evaluation bundle. The one-worker v1.2 run reached 40/40 DB connections at c=50 and failed its capacity gate.

| Service | c=1 | c=10 | c=25 | c=50 |
| --- | ---: | ---: | ---: | ---: |
| v1.2.0 | 52.448 | 80.476 | 93.985 | 84.377 |
| v2.0.0 | 45.326 | 78.613 | 69.474 | 63.011 |
| v2.1.0 | 55.833 | 122.849 | 264.136 | 226.466 |
| **v2.2.0** | **57.790** | **219.302** | **267.336** | **257.496** |

The [client](../../scripts/benchmark_latency.py) ran 20 warmups then 150 measured calls per level. Each used a fresh card, a common timestamp and email group, and amounts cycling through USD 120, 250 and 1,500. AST comparison against `b7edddc` preserved payloads, client logic outside profiling, arguments, projection and pass criteria. PGDATA used a Docker volume, pg_wal reported ext2/ext3, and both fsync and synchronous_commit were on. Three workers each have a pool of 12 plus 12 overflow, giving 72 slots within the 80-slot limit.

| Clients | HTTP p50 ms | p95 | p99 | Peak DB / 72 | Errors | Degraded |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.033 | 19.107 | 21.092 | 4 | 0 | 0 |
| 10 | 37.843 | 50.965 | 58.161 | 13 | 0 | 0 |
| 25 | 79.476 | 116.582 | 157.401 | 28 | 0 | 0 |
| 50 | 133.049 | 260.751 | 278.375 | 52 | 0 | 0 |

There were 680 unique transactions, zero duplicate IDs or keys and 680 each for outbox, projected and shadow. The three-worker metrics scrape returned HTTP 200 with 680 scores, durations and uncertainty widths each. The run measures a short burst on this machine. Sustained load, repeated hot cards and overflow histories need separate tests.

## Where the 65.9 ms went

The earlier estimate subtracted independent phase medians (13.91 ms) from client p50 (79.85 ms). The 65.94 ms difference cannot be assigned exactly to any single request. Two separate `--profile` runs now measure boundaries on each request. They use the same workload before and after the change. Treat these as diagnostics, separate from the throughput runs above.

The first ten rows form **core**. The next nine components form **remaining**. Adding those two subtotals reproduces mean client time within 0.001 ms using the unrounded rows. In the new baseline at 25 clients, 25.901 ms of core work plus 63.043 ms outside those timers accounts for 88.945 ms. Commit, cleanup and routing alone account for 42.800 ms. Pool checkout averages under 1 ms there. The residual `other_ms` still includes uninstrumented application work. That bucket has no finer attribution.

| Request mean (ms except SQL count) | v2.1 c25 | v2.2 c25 | v2.1 c50 | v2.2 c50 |
| --- | ---: | ---: | ---: | ---: |
| claim | 7.137 | 8.418 | 15.352 | 20.114 |
| history | 4.275 | 7.791 | 9.260 | 19.366 |
| persist | 3.954 | in claim | 8.296 | in claim |
| project | 5.622 | 5.624 | 11.683 | 15.186 |
| redis_read | 1.999 | 1.721 | 1.963 | 2.216 |
| redis_write | 1.853 | 1.998 | 1.851 | 1.446 |
| onnx_infer | 0.841 | 1.474 | 0.807 | 1.724 |
| shap | 0.188 | 0.401 | 0.178 | 0.414 |
| metrics | 0.028 | 0.028 | 0.027 | 0.030 |
| shadow_enqueue | 0.004 | 0.004 | 0.004 | 0.004 |
| core | 25.901 | 27.459 | 49.422 | 60.499 |
| pool_checkout_ms | 0.916 | 1.097 | 7.337 | 9.122 |
| tx_commit_ms | 13.769 | 14.620 | 19.618 | 26.504 |
| tx_cleanup_ms | 10.333 | 10.267 | 22.439 | 30.726 |
| redis_dispatch_ms | 7.445 | 7.912 | 12.305 | 14.834 |
| inference queue + wrapper | 2.741 | 3.226 | 5.855 | 7.320 |
| SHAP queue + wrapper | 0.939 | 1.119 | 1.925 | 2.538 |
| routing_ms | 18.698 | 0.406 | 39.711 | 0.536 |
| transport_ms | 5.217 | 4.472 | 14.126 | 9.416 |
| other_ms | 2.985 | 9.275 | 3.172 | 18.630 |
| remaining | 63.043 | 52.394 | 126.488 | 119.625 |
| total_http_ms | 88.945 | 79.853 | 175.910 | 180.124 |
| db_conn_hold_ms | 49.261 | 44.845 | 87.288 | 99.034 |
| event_loop_lag_ms | 5.363 | 5.801 | 13.948 | 16.113 |
| inference_wall_ms | 3.583 | 4.700 | 6.662 | 9.043 |
| shap_ms | 1.127 | 1.519 | 2.103 | 2.952 |
| redis_wall_ms | 11.297 | 11.632 | 16.119 | 18.495 |
| sql | 4.000 | 3.000 | 4.000 | 3.000 |

All rows below total HTTP are overlapping diagnostics. Connection hold sums checkout-to-checkin time across sessions. Event-loop lag measures the largest callback delay beyond the 5 ms cadence per request. Inference and SHAP wall times include dispatch and scheduling. Subtracting their inner timings gives the wrapper rows. Redis wall time includes read, write and dispatch. Commit and cleanup split transaction exit. Transport is client time outside the server timer.

At c=25, routing fell by 18.292 ms and mean HTTP by 9.092 ms. At c=50, mean HTTP rose by 4.214 ms. Higher history, commit and cleanup times absorbed the routing gain. Connection hold rose to 99.034 ms despite releasing the connection before feature and model work. These samples cannot isolate the effects of changing the model pair, SQL, cache and scheduling.

<details>
<summary>Per-phase distributions in ms, p50 / p95</summary>

| Phase | v2.1 c25 | v2.2 c25 | v2.1 c50 | v2.2 c50 |
| --- | ---: | ---: | ---: | ---: |
| claim | 6.898 / 12.450 | 8.150 / 15.198 | 14.243 / 25.639 | 19.433 / 34.822 |
| history | 3.517 / 10.098 | 6.798 / 15.336 | 7.318 / 21.594 | 17.822 / 34.441 |
| persist | 3.549 / 8.080 | in claim | 6.510 / 18.683 | in claim |
| project | 5.201 / 11.401 | 5.573 / 10.663 | 11.342 / 19.847 | 14.521 / 27.938 |
| redis_read | 1.467 / 5.181 | 1.267 / 4.056 | 1.317 / 5.399 | 1.192 / 6.386 |
| redis_write | 1.397 / 4.980 | 1.315 / 5.403 | 1.419 / 4.761 | 1.093 / 3.154 |
| onnx_infer | 0.615 / 2.378 | 1.137 / 3.283 | 0.606 / 1.978 | 1.382 / 3.669 |
| shap | 0.000 / 0.717 | 0.000 / 1.599 | 0.000 / 0.680 | 0.000 / 1.657 |
| metrics | 0.028 / 0.046 | 0.028 / 0.040 | 0.028 / 0.047 | 0.031 / 0.046 |
| shadow_enqueue | 0.004 / 0.005 | 0.003 / 0.005 | 0.004 / 0.006 | 0.004 / 0.005 |
| pool_checkout_ms | 0.036 / 0.065 | 0.049 / 0.424 | 0.038 / 56.316 | 0.056 / 69.087 |
| tx_commit_ms | 13.515 / 19.130 | 14.618 / 20.695 | 19.117 / 27.057 | 24.707 / 42.103 |
| tx_cleanup_ms | 9.265 / 18.870 | 9.730 / 19.343 | 21.901 / 35.748 | 32.167 / 52.482 |
| redis_dispatch_ms | 6.824 / 12.714 | 6.698 / 17.957 | 11.511 / 21.742 | 13.855 / 24.013 |
| routing_ms | 16.798 / 32.348 | 0.349 / 0.772 | 38.456 / 70.181 | 0.380 / 1.598 |
| transport_ms | 5.161 / 8.533 | 3.617 / 7.290 | 11.370 / 42.330 | 9.149 / 16.916 |
| other_ms | 2.948 / 3.591 | 8.889 / 15.173 | 3.105 / 3.889 | 18.053 / 29.695 |
| total_http_ms | 83.971 / 124.070 | 82.714 / 110.938 | 169.735 / 311.654 | 189.250 / 295.237 |
| db_conn_hold_ms | 48.793 / 65.879 | 45.327 / 61.748 | 82.352 / 130.021 | 102.783 / 142.610 |
| event_loop_lag_ms | 5.642 / 9.026 | 4.779 / 9.084 | 9.274 / 34.564 | 11.201 / 49.760 |
| inference_wall_ms | 3.431 / 5.922 | 4.191 / 9.386 | 5.724 / 11.425 | 8.803 / 14.083 |
| shap_ms | 0.000 / 4.793 | 0.000 / 6.463 | 0.000 / 8.368 | 0.000 / 13.023 |
| redis_wall_ms | 10.864 / 21.117 | 9.615 / 24.147 | 14.926 / 31.077 | 16.994 / 30.818 |

</details>

## Sequential SLA and failure recovery

Each p95 in ms uses 100 measured requests after 10 warmups. All 18 cells passed the strict 40 ms sequential limit.

| Path | Run | APPROVE | REVIEW | BLOCK |
| --- | ---: | ---: | ---: | ---: |
| Container | 1 | 11.337 | 13.203 | 13.500 |
| Container | 2 | 13.080 | 12.934 | 17.261 |
| Container | 3 | 11.653 | 13.762 | 14.696 |
| ASGI | 1 | 26.674 | 38.126 | 35.907 |
| ASGI | 2 | 34.887 | 30.953 | 35.862 |
| ASGI | 3 | 32.332 | 29.767 | 33.337 |

Release HTTP recorded 990 matched pairs, 990 projected outbox rows and 990 samples per metric before the outage drill. With Redis stopped, four USD 250 calls all returned HTTP 200 REVIEW in degraded mode, with zero HTTP 500s. The recovery probe returned 200 with `degraded=false`.

## v2.2.0 image accounting

In v2.2.0 the backend grew from 380,434,931 to 382,362,281 bytes (+1,927,350 bytes), below 400,000,000. The single v2.0 runtime directory held 1,160,888 bytes. The two runtime directories now hold 1,147,742 and 1,367,772 bytes (+1,354,626 raw). Two isolated scratch-image comparisons with the same `WORKDIR /app` and `COPY ml/ ./ml/` measured 1,588,378 bytes for v2.0 and 3,491,261 bytes for the pair. The 1,902,883-byte difference is 98.7% of the release increase. The scratch layer digest differs from the release layer. This estimates the packaging effect and leaves 24,467 bytes of the release difference unexplained by that comparison. Application code also changed. Dependency declarations and lockfile were unchanged. The forbidden serving package count was zero.

The rebuilt streaming worker measured 432,523,413 bytes. Both images ran as UID 10001 on read-only roots with zero mounts in isolated smoke checks. The worker runs relay and consumer commands. Drift runs separately in the ML environment. See the [release decision](../02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) and [reproduction commands](../../README.md).

---

## Historical results · WAVE_11 · PR-13 · Release v2.1.0

## Disk WAL and release decision

Keep three Uvicorn workers. The winning service scored 264.136 requests/s at 25 clients and 226.466 at 50, exceeding the historical one-worker thresholds of 93.985 and 84.377. The 16-column evaluation stack still loads the v2.0 LightGBM-1D bundle. The [v2.1 training result](../04-ml-reports/model-card.md) remains on hold. The throughput change measures serving code.

The [benchmark](../../scripts/benchmark_latency.py) sent 20 warmups and 150 measured calls at each concurrency. Each payload uses a new card, the same timestamp and gmail.com with addr1 110. Amounts cycle through 120, 250 and 1,500 USD. PostgreSQL used a volume for PGDATA and ext2/ext3 for pg_wal, with fsync and synchronous_commit enabled. Client latencies are in ms. DB peaks are samples. Historical rows come from the WAVE_10 measurements below.

| Clients | Build / workers | RPS | p50 | p95 | p99 | Errors | Degraded | DB peak | Saturated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | v1.2 / 1 | 52.448 | 18.611 | 23.836 | 28.155 | 0% | 0 | 2/40 | False |
| 1 | v2.0 / 3 | 45.326 | 20.959 | 29.941 | 33.946 | 0% | 0 | 5/72 | False |
| 1 | v2.1 / 3 | 55.833 | 17.832 | 21.161 | 22.431 | 0.000% | 0 | 5/72 | False |
| 10 | v1.2 / 1 | 80.476 | 120.546 | 156.286 | 168.494 | 0% | 0 | 11/40 | False |
| 10 | v2.0 / 3 | 78.613 | 125.001 | 145.057 | 154.158 | 0% | 0 | 13/72 | False |
| 10 | v2.1 / 3 | 122.849 | 76.196 | 105.762 | 126.606 | 0.000% | 0 | 13/72 | False |
| 25 | v1.2 / 1 | 93.985 | 265.700 | 332.255 | 382.533 | 0% | 0 | 26/40 | False |
| 25 | v2.0 / 3 | 69.474 | 339.348 | 413.561 | 450.975 | 0% | 0 | 28/72 | False |
| 25 | v2.1 / 3 | 264.136 | 80.501 | 129.184 | 168.981 | 0.000% | 0 | 28/72 | False |
| 50 | v1.2 / 1 | 84.377 | 537.848 | 850.783 | 1004.242 | 0% | 0 | 40/40 | True |
| 50 | v2.0 / 3 | 63.011 | 676.284 | 991.038 | 997.265 | 0% | 0 | 53/72 | False |
| 50 | v2.1 / 3 | 226.466 | 146.175 | 298.785 | 354.855 | 0.000% | 0 | 52/72 | False |

The v2.1 release run exited 0 with 680 transactions, zero duplicate external IDs or idempotency keys and 680/680 for outbox, projection and shadow. Three pools of 12 plus 12 overflow allow 72 connections. This is a short local measurement with a skewed key and no eligible email history at the shared timestamp. Sustained load, event-time diversity, repeated cards and skewed device traffic need independent testing.

## Phase timings at 25 clients

Both instrumented runs used three workers and 150 measured calls at this level. The v2.0 probe ran levels 1 and 25 (340 total including warmups). The v2.1 probe ran all four (680). Sampling overhead and prior population differ. Each pair is p50 / p95 in ms. Transaction timers include nested operations, so percentiles cannot be added.

| Phase | v2.0 | v2.1 |
| --- | ---: | ---: |
| INSERT and advisory lock | 313.3704 / 413.2891 | 6.7452 / 11.3231 |
| History SELECT | 1.6877 / 8.5712 | 3.5487 / 9.4950 |
| Persist prediction, case and outbox | 0.8990 / 2.2167 | 3.1069 / 7.5357 |
| First commit and session close | 6.5848 / 10.2355 | 10.6359 / 18.9289 |
| Projection marker UPDATE | 0.9924 / 2.3120 | 4.5283 / 7.6643 |
| Second commit and session close | 3.2395 / 5.2231 | 10.3897 / 16.4946 |
| Redis read | 0.5227 / 1.3627 | 1.4623 / 4.0041 |
| Redis write | 0.6478 / 3.2627 | 1.5135 / 4.7967 |
| ONNX | 0.2450 / 0.6472 | 0.6097 / 2.3881 |
| Scoring metrics | 0.0378 / 0.0500 | 0.0267 / 0.0400 |
| Total HTTP | 345.195 / 456.844 | 79.847 / 102.468 |

The peak number of waiting email advisory locks fell from 24 to zero. Only the card key still serializes scoring. The v2.0 SELECT always evaluated five distinct counts and two amount sums along with recovery counts, pending outbox, rules and model revision. Even below 500 visits, it had to plan the aggregates and evaluate a JSONB domain predicate with no dedicated index. V2.1 keeps cardinality and recovery checks in the warm SELECT. Only a Lua cap signal and an incomplete or saturated range trigger the extra aggregate query. More simultaneous database work raised the measured SELECT p95. At one client it fell from 0.7373 to 0.7112 ms. These wall times include scheduling and network waits.

The warm path uses INSERT, SELECT, a single data-modifying CTE and UPDATE, plus one Redis read and one committed projection by EVALSHA. The Lua read checks receipts, limits windows by score, counts unique endpoints and reports full keys with ZCARD. Projection uses score and rank pruning, ZADD NX, expiry, a deduplication receipt and queue state. Metrics update mapped shards on tmpfs, with aggregation on scrape. The entrypoint clears stale shards once before Uvicorn starts.

### Compiled lock statement

The live SQLAlchemy hook captured this statement on a warmed request with card `card_ordinary`, device `ordinary-device` and email domain `gmail.com`.

```sql
INSERT INTO transactions (id, external_tx_id, idempotency_key, card_uid, device_id, amount, tx_timestamp, features) VALUES ($1::UUID, $2::VARCHAR, $3::VARCHAR, $4::VARCHAR, $5::VARCHAR, $6::NUMERIC(9, 2), $7::TIMESTAMP WITH TIME ZONE, $8::JSONB) ON CONFLICT DO NOTHING RETURNING transactions.id, transactions.external_tx_id, transactions.idempotency_key, transactions.card_uid, transactions.device_id, transactions.amount, transactions.tx_timestamp, transactions.features, pg_advisory_xact_lock($9::INTEGER, hashtext($10::VARCHAR)) AS pg_advisory_xact_lock_1
```

The ordered bind names are `id`, `external_tx_id`, `idempotency_key`, `card_uid`, `device_id`, `amount`, `tx_timestamp`, `features`, `pg_advisory_xact_lock_2` and `hashtext_1`. The last two values are 4061 and `card_ordinary`. The old substring assertion also counted the alias `pg_advisory_xact_lock_1`. The [corrected check](../../tests/test_hot_path.py) counts calls per statement and sums them over the request. The observed counts were 1, 0, 0 and 0. The 24 other cards all completed before the paused first transaction on the shared device and email key resumed. A subsequent probe saw 25 cards.

On duplicate identities, ON CONFLICT DO NOTHING prevents a uniqueness failure from aborting the transaction. Nineteen replay paths used SAVEPOINTs. All 20 responses matched, PostgreSQL reported zero deadlocks, and the transaction, prediction, case, outbox, shadow and Redis member each existed exactly once.

## Experiments and rejected builds

Build A compared two workers (20 + 15 each) and three (12 + 12 each). Both exited 1. The two-worker run had 678/680 projections, the three-worker run 677/680. Each had all 680 transactions and shadow scores, with zero duplicate IDs and keys. These runs disqualify the two-worker option. Only three workers were evaluated after reusing parameterized SQL statements. The final gain cannot be attributed solely to worker count.

An intermediate build B lacked a UUID bind for the review CTE. It returned 503 on that path and persisted only 228 transactions. Its rates include errors and cannot count as successful throughput. The final statement generates a new UUID in PostgreSQL per inserted case. The instrumented final rerun exited 0 and independently matched all 680 records.

| Clients | Build / workers | RPS | p50 | p95 | p99 | Errors | Degraded | DB peak | Saturated |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | A / 2 | 43.225 | 21.207 | 31.063 | 33.434 | 0.000% | 0 | 3/70 | False |
| 10 | A / 2 | 144.119 | 64.347 | 76.793 | 81.172 | 0.000% | 0 | 12/70 | False |
| 25 | A / 2 | 151.632 | 152.837 | 176.477 | 261.534 | 0.000% | 0 | 27/70 | False |
| 50 | A / 2 | 156.648 | 280.253 | 497.296 | 515.401 | 0.000% | 2 | 49/70 | False |
| 1 | A / 3 | 50.014 | 19.927 | 23.019 | 23.872 | 0.000% | 0 | 4/72 | False |
| 10 | A / 3 | 179.273 | 52.085 | 65.902 | 70.969 | 0.000% | 0 | 13/72 | False |
| 25 | A / 3 | 187.829 | 108.832 | 194.792 | 231.770 | 0.000% | 3 | 27/72 | False |
| 50 | A / 3 | 191.509 | 186.349 | 384.326 | 439.042 | 0.000% | 0 | 53/72 | False |
| 1 | B / 3 | 84.316 | 9.600 | 19.063 | 21.800 | 66.667% | 0 | 4/72 | False |
| 10 | B / 3 | 191.403 | 38.905 | 74.630 | 100.909 | 66.667% | 0 | 13/72 | False |
| 25 | B / 3 | 269.493 | 70.617 | 125.657 | 181.474 | 66.667% | 0 | 28/72 | False |
| 50 | B / 3 | 276.014 | 134.345 | 236.596 | 320.267 | 66.667% | 0 | 48/72 | False |
| 1 | Final profile / 3 | 53.376 | 18.251 | 22.412 | 28.033 | 0.000% | 0 | 4/72 | False |
| 10 | Final profile / 3 | 125.201 | 75.151 | 98.026 | 124.496 | 0.000% | 0 | 13/72 | False |
| 25 | Final profile / 3 | 252.702 | 79.847 | 102.468 | 135.608 | 0.000% | 0 | 28/72 | False |
| 50 | Final profile / 3 | 236.310 | 180.768 | 302.788 | 324.480 | 0.000% | 0 | 51/72 | False |

## Sequential SLA and resilience

Each cell is a client p95 in ms for 100 requests after 10 warmups. All 18 passed the strict 40 ms threshold.

| Transport | Run | APPROVE | REVIEW | BLOCK |
| --- | ---: | ---: | ---: | ---: |
| Container | 1 | 15.471 | 14.215 | 14.440 |
| Container | 2 | 14.089 | 14.805 | 14.355 |
| Container | 3 | 14.567 | 15.010 | 16.753 |
| ASGI | 1 | 26.068 | 25.967 | 25.401 |
| ASGI | 2 | 27.226 | 26.668 | 26.145 |
| ASGI | 3 | 26.506 | 28.609 | 26.177 |

HTTP 200 scrapes parsed as Prometheus 0.0.4 with three counter shards. Requests, duration counts and width counts matched 680 in Disk-WAL and 990 in sequential HTTP. All 990 sequential projections and shadows completed. Four USD 250 scores while Redis was stopped returned HTTP 200 REVIEW with degradation. Restart restored normal scoring. No HTTP 500 occurred in the drill. Each disposable stack left zero containers, volumes and networks.

```powershell
python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25,50 --requests-per-level 150 --warmup 20
python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25,50 --requests-per-level 150 --warmup 20 --profile
python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40 --outage-drill
python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
```

## Historical WAVE_10 · PR-12 · Release v2.0.0

## Disk WAL on the same host

Three workers avoided the 40-connection ceiling of the older release. Throughput fell at every concurrency level. At 50 clients, p95 rose from 850.783 ms to 991.038 ms. This comparison changes both the server and the workload it performs, including graph history and entity locks. It cannot isolate the effect of adding processes.

Both runs used the same 20 warmups and 150 measurements per level. PostgreSQL reported max_connections 100, PGDATA on a volume, pg_wal on ext2/ext3, fsync on and synchronous_commit on. Each level started with the breaker closed. Peak connections are sampled. Latencies are client milliseconds.

| Clients | Release / workers | RPS | p50 | p95 | p99 | Errors | Degraded | DB peak / limit | Reached |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | v1.2 / 1 | 52.448 | 18.611 | 23.836 | 28.155 | 0% | 0/150 | 2/40 | No |
| 1 | v2.0 / 3 | 45.326 | 20.959 | 29.941 | 33.946 | 0% | 0/150 | 5/72 | No |
| 10 | v1.2 / 1 | 80.476 | 120.546 | 156.286 | 168.494 | 0% | 0/150 | 11/40 | No |
| 10 | v2.0 / 3 | 78.613 | 125.001 | 145.057 | 154.158 | 0% | 0/150 | 13/72 | No |
| 25 | v1.2 / 1 | 93.985 | 265.700 | 332.255 | 382.533 | 0% | 0/150 | 26/40 | No |
| 25 | v2.0 / 3 | 69.474 | 339.348 | 413.561 | 450.975 | 0% | 0/150 | 28/72 | No |
| 50 | v1.2 / 1 | 84.377 | 537.848 | 850.783 | 1004.242 | 0% | 0/150 | 40/40 | Yes |
| 50 | v2.0 / 3 | 63.011 | 676.284 | 991.038 | 997.265 | 0% | 0/150 | 53/72 | No |

The baseline rerun used the archived v1.2.0 source, its 60/40 blend and a separate image tag. It exited 1 because the connection limit was reached at 50. The v2 run exited 0. Each run produced 680 unique transactions, zero duplicate IDs or keys and exactly 680 outbox records, projections and shadow scores. This measures projection and shadow completion only. The clients share a domain and region. Measure advisory lock wait time under both dispersed and concentrated keys before changing the pool or relaxing serialization.

## Sequential SLA and recovery

Each cell is p95 in ms for 100 measured calls after 10 warmups. The 40 ms limit applies to each cell independently. All 18 passed.

| Path | Run | APPROVE | REVIEW | BLOCK |
| --- | ---: | ---: | ---: | ---: |
| Release HTTP | 1 | 26.507 | 25.227 | 23.948 |
| Release HTTP | 2 | 25.973 | 22.148 | 25.088 |
| Release HTTP | 3 | 21.864 | 26.110 | 20.686 |
| Host ASGI | 1 | 38.139 | 33.857 | 36.408 |
| Host ASGI | 2 | 37.165 | 37.908 | 33.763 |
| Host ASGI | 3 | 36.748 | 36.523 | 35.236 |

Before the outage, the HTTP stack recorded 990 outbox rows, projections and shadow scores. A scrape of `GET /metrics` returned HTTP 200 and combined three processes. Requests, duration observations and interval widths each totaled 990. The disk run independently matched 680 for each metric. Stopping Redis produced four HTTP 200 REVIEW results at USD 250 with the degraded header set and zero HTTP 500s. Restarting Redis restored HTTP 200 with the header cleared. Each project left zero containers, volumes or networks.

Run the [benchmark](../../scripts/benchmark_latency.py) after building the backend with the [current bundle](../../README.md).

```powershell
python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25,50 --requests-per-level 150 --warmup 20
python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40 --outage-drill
python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
```

## Historical WAVE_07.5 · PR-09.1 · Local latency and resilience

The full-velocity disk run passed at all three concurrency levels. Sequential runs passed the 40 ms gate. At 25 concurrent clients, p95 was 316.420 ms. The sequential threshold does not describe concurrent latency.

## Disk WAL before and after

The same command used 20 warmups and 150 measured requests at each level. PostgreSQL used a project-owned volume, ext2/ext3 for pg_wal, fsync on, synchronous_commit on, and no tmpfs. The client checked CLOSED before each level without resetting the breaker. Every current response must carry an explicit degradation header. The benchmark fails on degraded work, HTTP errors, incomplete writes or a sampled peak reaching the 40-connection API cap.

```powershell
python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25 --requests-per-level 150 --warmup 20
```

| Wave | Clients | RPS | p50 ms | p95 ms | p99 ms | Errors | Degraded | Peak / API cap | At cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 07 | 1 | 52.488 | 19.011 | 22.191 | 24.621 | 0% | 0/150 | 2/15 | No |
| 07 | 10 | 122.343 | 77.383 | 114.684 | 120.877 | 0% | 150/150 | 11/15 | No |
| 07 | 25 | 133.500 | 178.225 | 245.919 | 285.345 | 0% | 150/150 | 15/15 | Yes |
| 07.5 | 1 | 51.879 | 19.088 | 21.759 | 25.171 | 0% | 0/150 | 2/40 | No |
| 07.5 | 10 | 94.045 | 103.862 | 136.776 | 147.338 | 0% | 0/150 | 11/40 | No |
| 07.5 | 25 | 99.615 | 243.494 | 316.420 | 374.349 | 0% | 0/150 | 26/40 | No |

All 60 current warmups had zero errors and zero degraded responses. SQL confirmed 510 distinct external IDs, 510 distinct keys, 510 outbox rows, 510 projections, zero pending and 510 shadows. The prior run had 338 pending. Prior rates at 10 and 25 clients include fallback handling that omitted velocity work. The sampler counts other client backends, including idle pool connections, against a server limit of 100. This short test used new cards and cannot characterize a hot card or sustained saturation.

## Redis stop and start

With the release backend running, stopping Redis produced four HTTP 200 responses for four USD 250 requests on one card. Each returned REVIEW and `X-Fraud-Degraded-Mode: true`. SQL showed four review cases and four degraded, unprojected outbox rows. Replaying the first key triggered the fifth failure and opened the circuit with four transactions still pending. Readiness reported degraded. After Redis restarted and the five-second cooldown elapsed, the next affected-card request returned 200 with the header false. The logs showed OPEN, HALF_OPEN and recovery to CLOSED once each. SQL showed five projected rows. No HTTP 500 occurred.

## Sequential client p95 in ms

| Topology | Run | APPROVE | REVIEW | BLOCK |
| --- | ---: | ---: | ---: | ---: |
| Release HTTP | 1 | 14.578 | 16.475 | 16.161 |
| Release HTTP | 2 | 15.264 | 15.226 | 17.409 |
| Release HTTP | 3 | 14.130 | 15.972 | 16.372 |
| Host ASGI | 1 | 32.398 | 35.165 | 37.983 |
| Host ASGI | 2 | 33.942 | 38.244 | 35.664 |
| Host ASGI | 3 | 35.244 | 39.598 | 36.158 |

Each cell contains 100 observations after 10 warmups. REVIEW and BLOCK use explicit benchmark rules. The Release HTTP run recorded 990/990/990 outbox rows, projections and shadows. The slowest ASGI cell had 0.402 ms of margin. All disposable stacks left zero containers, volumes and networks.

```powershell
python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40
python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
```

## Historical WAVE_07 · PR-09

**Local sequential SLA passes. Concurrent full-feature serving remains unverified.** The final PostgreSQL disk run returned zero HTTP errors, yet every measured request at levels 10 and 25 used degraded mode. These two rates describe fallback capacity. Do not use them to size normal scoring.

## Disk-backed PostgreSQL

```powershell
python scripts/benchmark_latency.py --mode container-disk-load --concurrency 1,10,25 --requests-per-level 150 --warmup 20
```

The separate HTTP client uses persistent connections on the Docker bridge against `POST /v1/scoring`. Each worker issues sequential requests with fresh IDs and cards. Amounts cycle through USD 120, 250 and 1,500. Levels run in order without resetting the breaker. Each level has 20 warmups and 150 measured requests. RPS includes the entire batch elapsed time. Latencies include response decoding. HTTP error rate and the degraded header are counted separately.

The benchmark override replaces PostgreSQL tmpfs with project-local named volumes, checks the data mount and inspects the filesystem under pg_wal. Docker reported ext2/ext3, fsync on and synchronous_commit on. This measures the Docker VM disk, with no evidence of physical host power-loss protection. The standard release file retains ephemeral storage. All benchmark stacks are disposable.

| Concurrency | RPS | p50 ms | p95 ms | p99 ms | HTTP error | Degraded / 150 | DB connections peak / max | API pool at limit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 52.488 | 19.011 | 22.191 | 24.621 | 0% | 0 | 2 / 100 | No |
| 10 | 122.343 | 77.383 | 114.684 | 120.877 | 0% | 150 | 11 / 100 | No |
| 25 | 133.500 | 178.225 | 245.919 | 285.345 | 0% | 150 | 15 / 100 | Yes |

Warmup degraded counts were 0, 18 and 20. The 10-second cooldown can span multiple levels. The sampler counts other client backends in pg_stat_activity. Reaching the 5 + 10 API pool limit is an indicator, not a measurement of pool wait. The database remained below its connection ceiling. The 40 ms threshold applies to the sequential regression suite.

All 510 transactions had distinct IDs and keys. All 510 had outbox records and shadow predictions. 172 were projected. The 338 pending markers were flagged degraded. The run used new cards, so later affected-card activity did not repair them before teardown. Backfill pending entries before depending on complete velocity history. A queue absorbs a finite burst and cannot guarantee sustained throughput.

### Earlier measurements and saturation

The first implementation on the pre-blend bundle returned p95 of 21.922 / 142.038 / 288.307 ms at 1 / 10 / 25 with 0 / 0 / 129 measured degraded responses and 309 of 510 shadow rows. The first DualONNX run with the old 64-entry queue returned p95 of 21.331 / 133.532 / 307.508 ms, 0 / 0 / 6 degraded responses, 503 projected and 315 shadow predictions. All had zero HTTP errors. A deterministic backlog test reproduced the 64-entry limit. The final queue is bounded at 512, with an eight-second shutdown drain budget. The disk gate now checks for missing shadow rows and unexplained projection gaps. It leaves HTTP success and degraded-mode rates separately visible.

## Redis outage

The default velocity budget is 15 ms per operation, with three consecutive failures opening the breaker and a single probe after ten seconds. In an isolated release stack, stopping Redis produced four HTTP 200 REVIEW responses for four USD 250 transactions with `X-Fraud-Degraded-Mode: true`, four review cases and four pending projections. After restart and cooldown the next request on the same card returned header false and all five rows were projected. Injected timeout and disconnect tests measured open-circuit bypass at 0.0077 and 0.0066 ms.

## Sequential regression

| Topology | Run | APPROVE | REVIEW | BLOCK |
| --- | ---: | ---: | ---: | ---: |
| Container | 1 | 15.209 | 15.000 | 14.701 |
| Container | 2 | 14.191 | 13.565 | 15.266 |
| Container | 3 | 12.909 | 14.294 | 14.154 |
| Host ASGI | 1 | 25.608 | 36.448 | 26.412 |
| Host ASGI | 2 | 25.758 | 35.387 | 27.528 |
| Host ASGI | 3 | 27.030 | 26.063 | 26.013 |

All values are p95 milliseconds. Both commands used 100 samples, 3 runs, 10 warmups and threshold 40 ms, exit 0. The release run retained 990 outbox, projection and shadow rows. The preceding smaller-queue build also passed with maxima 15.712 and 32.402 ms. All owned containers, volumes and networks were removed.

---

## Historical WAVE_06.5 · PR-08.1 · Scoring latency

**Local SLA gate PASS.** All nine uninstrumented p95 values per topology are strictly below 40 ms. Release HTTP peaks at 15.580 ms and host ASGI at 27.300 ms. The baseline at commit `c8718f8` also passed. This run did not reproduce the 51–80 ms host measurements from WAVE_05.5.

## Protocol

Use the local release images built from the same checkout and the locked Python environment. Run one topology at a time.

```powershell
python scripts/benchmark_latency.py --mode container --samples 100 --runs 3 --warmup 10 --threshold-ms 40
python scripts/benchmark_latency.py --mode asgi --samples 100 --runs 3 --warmup 10 --threshold-ms 40
```

Add `--profile` to collect the phase tables. The baseline used the same probe and workload from memory before application changes. Each experiment used its own Compose project with migrations to head. Requests are sequential, with 10 warmups and 100 scored samples per action per run, rotating the first action. Every request has a fresh card, transaction ID and idempotency key. USD 120 uses the model. Rules force REVIEW at 200 and BLOCK at 300. The client checks every HTTP status and decision. The p95 timer includes request construction, transport, response body and decoding. A single miss fails the command.

Release HTTP uses a separate read-only client container on the Compose network, persistent HTTP, Uvicorn, Redis with AOF and PostgreSQL on the release tmpfs. Both release measurements after the change recorded 990 outbox rows, 990 projected and 990 shadow predictions including warmups. Host ASGI uses HTTPX in process and loopback ports to the ephemeral test database and Redis. The two setups also differ in Python, persistence and server path. Their latency difference cannot isolate the Windows/WSL2 bridge alone. This measures single-client latency with ephemeral storage. Sustained throughput, production disk fsync latency and crash recovery across host loss require separate evidence.

## Client p95 in milliseconds

| Mode | Measurement | Run | APPROVE | REVIEW | BLOCK | Exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| container | Before, profiled | 1 | 14.533 | 15.262 | 15.495 | 0 |
| container | Before, profiled | 2 | 15.187 | 15.893 | 15.231 | 0 |
| container | Before, profiled | 3 | 14.573 | 15.763 | 15.530 | 0 |
| container | After, profiled | 1 | 14.679 | 18.386 | 14.788 | 0 |
| container | After, profiled | 2 | 14.115 | 14.892 | 14.313 | 0 |
| container | After, profiled | 3 | 12.783 | 14.720 | 15.147 | 0 |
| asgi | Before, profiled | 1 | 36.732 | 36.021 | 36.920 | 0 |
| asgi | Before, profiled | 2 | 38.704 | 35.835 | 36.959 | 0 |
| asgi | Before, profiled | 3 | 36.177 | 36.951 | 35.192 | 0 |
| asgi | After, profiled | 1 | 25.900 | 26.491 | 38.463 | 0 |
| asgi | After, profiled | 2 | 25.125 | 27.397 | 26.829 | 0 |
| asgi | After, profiled | 3 | 24.977 | 26.769 | 28.541 | 0 |
| container | Final | 1 | 14.398 | 15.580 | 15.248 | 0 |
| container | Final | 2 | 13.926 | 14.963 | 15.070 | 0 |
| container | Final | 3 | 12.974 | 14.015 | 14.412 | 0 |
| asgi | Final | 1 | 27.093 | 27.300 | 25.777 | 0 |
| asgi | Final | 2 | 26.151 | 26.080 | 26.403 | 0 |
| asgi | Final | 3 | 26.122 | 26.076 | 25.697 | 0 |

## Phase breakdown

Each cell gives median / p95 in ms over 300 measured requests per action, except `sql` which counts synchronous application statements. SQL counts exclude protocol BEGIN/COMMIT, pool probes and the separate shadow session. `db_tx1_total` includes checkout, history, Redis read, calibrated ONNX, explanations and commit. `pool_ping` is nested in transaction times. Percentiles must not be added. The APPROVE SHAP time measures the early return. Timings are attached only by the isolated benchmark wrapper.

### Release HTTP

| Phase | APPROVE before | APPROVE after | REVIEW before | REVIEW after | BLOCK before | BLOCK after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pool_ping | 1.6229 / 2.0200 | 0.0000 / 0.0000 | 1.6555 / 2.0190 | 0.0000 / 0.0000 | 1.6521 / 2.0023 | 0.0000 / 0.0000 |
| redis_read | 0.4101 / 0.5221 | 0.4228 / 0.5667 | 0.4180 / 0.5394 | 0.4399 / 0.6437 | 0.4252 / 0.5435 | 0.4202 / 0.5719 |
| onnx_infer | 0.1355 / 0.1928 | 0.1309 / 0.1737 | 0.1412 / 0.2007 | 0.1413 / 0.2200 | 0.1405 / 0.1887 | 0.1333 / 0.1791 |
| shap | 0.0015 / 0.0019 | 0.0016 / 0.0019 | 0.3748 / 0.4460 | 0.3852 / 0.5092 | 0.3797 / 0.4618 | 0.3835 / 0.4601 |
| db_tx1_total | 7.0462 / 7.9587 | 6.0931 / 7.4927 | 7.6293 / 8.7200 | 6.8491 / 8.7184 | 7.7737 / 8.6539 | 6.6991 / 8.0554 |
| redis_write | 0.4968 / 1.2203 | 0.4149 / 0.5247 | 0.4995 / 1.2795 | 0.4332 / 0.5671 | 0.5111 / 1.2289 | 0.4179 / 0.5481 |
| db_tx2_projected | 3.5185 / 4.1365 | 1.2621 / 1.5190 | 3.5552 / 4.1682 | 1.3017 / 1.6192 | 3.5601 / 4.1600 | 1.2485 / 1.5944 |
| shadow_enqueue | 0.0040 / 0.0045 | 0.0040 / 0.0046 | 0.0040 / 0.0048 | 0.0041 / 0.0057 | 0.0040 / 0.0045 | 0.0040 / 0.0047 |
| total_ms | 13.1857 / 14.8702 | 11.7684 / 14.1146 | 13.8886 / 15.7515 | 12.7899 / 16.6481 | 14.0272 / 15.4771 | 12.5613 / 14.7798 |
| sql | 5 / 5 | 4 / 4 | 5 / 5 | 4 / 4 | 5 / 5 | 4 / 4 |

### Host ASGI

| Phase | APPROVE before | APPROVE after | REVIEW before | REVIEW after | BLOCK before | BLOCK after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pool_ping | 4.8518 / 6.3568 | 0.0000 / 0.0000 | 4.8282 / 6.1819 | 0.0000 / 0.0000 | 4.8253 / 6.3984 | 0.0000 / 0.0000 |
| redis_read | 0.9984 / 1.2199 | 0.9958 / 1.1836 | 1.0160 / 1.1847 | 1.0042 / 1.2139 | 1.0001 / 1.1919 | 1.0254 / 1.7754 |
| onnx_infer | 0.1834 / 0.2345 | 0.1796 / 0.2323 | 0.1852 / 0.2321 | 0.1789 / 0.2278 | 0.1858 / 0.2637 | 0.1834 / 0.3062 |
| shap | 0.0015 / 0.0019 | 0.0015 / 0.0018 | 0.3802 / 0.4998 | 0.3749 / 0.4955 | 0.3829 / 0.4782 | 0.3852 / 0.5583 |
| db_tx1_total | 16.8227 / 20.3476 | 12.1682 / 13.9511 | 17.0666 / 19.8186 | 13.0629 / 14.8698 | 17.4026 / 19.7576 | 13.2228 / 20.0226 |
| redis_write | 1.4378 / 1.7446 | 1.0107 / 1.1932 | 1.4568 / 1.7164 | 1.0198 / 1.2741 | 1.4608 / 1.8430 | 1.0446 / 1.5545 |
| db_tx2_projected | 11.6682 / 13.5091 | 5.7016 / 6.2353 | 11.6977 / 13.4913 | 5.7744 / 6.6423 | 11.5963 / 13.6556 | 5.7979 / 7.4876 |
| shadow_enqueue | 0.0046 / 0.0056 | 0.0043 / 0.0050 | 0.0046 / 0.0053 | 0.0044 / 0.0052 | 0.0046 / 0.0059 | 0.0044 / 0.0059 |
| total_ms | 32.1088 / 37.7531 | 23.0371 / 25.1614 | 32.9973 / 36.1899 | 24.0056 / 27.1652 | 32.9496 / 36.9362 | 24.1876 / 35.2947 |
| sql | 5 / 5 | 4 / 4 | 5 / 5 | 4 / 4 | 5 / 5 | 4 / 4 |

## What changed

- The warm path drops from five SQL statements to four. A PostgreSQL row revision check rides the existing history SELECT. Model metadata is immutable in the local cache. A committed promote or rollback clears it, and a changed revision from another replica forces a reload. Cold paths still use five statements. Recovery of stale projections can need extra queries.
- The API pool no longer pings every checkout. A stale socket can surface a 503 on the first request after disconnect. Retry with the same idempotency key. Background service pools keep their original pre-ping default.
- Load Lua at startup. redis-py already used EVALSHA and reloads on NOSCRIPT. Preloading removes the cold miss. There was no per-request Lua source transfer to eliminate.
- TX1 retains transaction-scoped locks, uniqueness arbitration, atomic prediction/case/outbox writes and synchronous commit. Redis advances only after TX1. TX2 uses one parameterized, conditional UPDATE with synchronous commit still on. The shadow enqueue now follows the marker attempt in a finally block, avoiding two concurrent writers to the same row on the normal path. A failed projection remains repairable on replay.
- For REVIEW, TX2 p95 fell from 13.4913 to 6.6423 ms on the host and 4.1682 to 1.6192 ms in Release. Host pool ping p95 fell from 6.1819 ms to zero. SHAP p95 remained below 1 ms, so the explainer was unchanged. The combined changes do not establish individual causal savings for each operation. Release profiled REVIEW p95 rose from 15.7515 to 16.6481 ms even as the median fell.

## Integrity checks

The concurrency drill returned 20 HTTP 200 responses and one transaction, prediction, case, outbox entry, shadow prediction and Redis member. A PostgreSQL trigger checked `synchronous_commit = on` inside TX1. Fault injection left zero orphan rows. The stream replay and stale-model schema rejection tests passed. No transaction isolation setting, migration, API contract or model policy changed.
