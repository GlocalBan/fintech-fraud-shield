# WAVE_11 · PR-13 · Release v2.1.0

## Disk WAL and release decision

Keep three Uvicorn workers. The winning service scored 264.136 requests/s at 25 clients and 226.466 at 50, exceeding the historical one-worker thresholds of 93.985 and 84.377. The 16-column evaluation stack still loads the v2.0 LightGBM-1D bundle. The [v2.1 training result](../04-ml-reports/model-card.md) remains on hold. The throughput change measures serving code.

The [benchmark](../../scripts/benchmark_latency.py) sent 20 warmups and 150 measured calls at each concurrency. Each payload uses a new card, the same timestamp and gmail.com with addr1 110. Amounts cycle through 120, 250 and 1,500 USD. PostgreSQL used a volume for PGDATA and ext2/ext3 for pg_wal, with fsync and synchronous_commit enabled. Client latencies are in ms. DB peaks are samples. Historical rows come from the WAVE_10 measurements below.

| Clients | Build / workers | RPS | p50 | p95 | p99 | Errors | Degraded | DB peak | Saturated |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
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
|---|---:|---:|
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
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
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
|---|---:|---:|---:|---:|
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
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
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
|---|---:|---:|---:|---:|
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
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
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
|---|---:|---:|---:|---:|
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
|---:|---:|---:|---:|---:|---:|---:|---:|---|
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
|---|---:|---:|---:|---:|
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
|---|---|---:|---:|---:|---:|---:|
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
|---|---:|---:|---:|---:|---:|---:|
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
|---|---:|---:|---:|---:|---:|---:|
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
