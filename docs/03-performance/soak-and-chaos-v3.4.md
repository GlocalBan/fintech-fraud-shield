# v3.4 release verification on disk-backed storage


## Packaged release · L1_RUNTIME

| Image | Bytes | UID:GID | Image ID |
| --- | --- | --- | --- |
| backend | 382420063 | 10001:10001 | sha256:edb1646266aa5a899104c0a25c4bd8ac733d07c3c7653f343ac99d0baa14a75d |
| worker | 119535698 | 10001:10001 | sha256:de5536cd671e50ab199dc39ae857d3ac415601ef06ddb5faa3af5ff434ee69ca |

Each workload uses a fresh project, PostgreSQL and Redis AOF named volumes, no database host ports, and synchronous WAL with fsync enabled. The coordinator checks live mounts and root filesystem flags.

| Project | Revision | Read-only containers | Bind mounts | Remaining containers / volumes / networks |
| --- | --- | --- | --- | --- |
| fraud-w2-c0c4929445904d2e | build | n/a | 0 | [0, 0, 0] |
| fraud-w2-8569a4e2f1ce40bf | 0010_outbox_pending_age | backend, client, postgres, redis | 0 | [0, 0, 0] |
| fraud-w2-b9c342541078452f | 0010_outbox_pending_age | backend, client, postgres, redis | 0 | [0, 0, 0] |
| fraud-w2-01483f87b9e24f17 | 0010_outbox_pending_age | backend, postgres, redis | 0 | [0, 0, 0] |
| fraud-w2-6067717e4aef4b3f | 0010_outbox_pending_age | backend, postgres, redis | 0 | [0, 0, 0] |
| fraud-w2-39d9d8567ef3472a | 0010_outbox_pending_age | backend, outbox-relay, postgres, redis, redpanda, stream-consumer | 0 | [0, 0, 0] |
| fraud-w2-86722417bb91451f | 0010_outbox_pending_age | backend, outbox-relay, postgres, redis, redpanda, stream-consumer | 0 | [0, 0, 0] |
| fraud-w2-ae04ee7a434144ba | 0010_outbox_pending_age | backend, postgres, redis | 0 | [0, 0, 0] |


## H16 · Pending-age index and write cost

Wave 1 measured the oldest pending row with EXPLAIN (ANALYZE, BUFFERS) on 202,000 rows with 2,000 pending. The partial index reduced median shared buffers from 2,010 to 3, median time from 1.5365 to 0.046 ms and p95 from 1.835 to 0.054 ms. It occupied 65,536 bytes with zero heap fetches.

One uncapped run per level, 20 warmups and 150 measured attempts. Both latency and goodput use HTTP 200. The [v3.0.0 medians](latency-benchmark-report.md) cover three runs. These differences include host load, admission, client and release changes. Isolated index DML cost remains NOT_VERIFIED.

| c | Warm 200 | 200 | 503 | 500 | Other | v3.0 RPS | 0010 RPS | Change | v3.0 p95 ms | 0010 p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25 | 20 | 150 | 0 | 0 | 0 | 259.55 | 304.2286 | +17.21% | 112.438 | 106.9777 |
| 50 | 20 | 133 | 17 | 0 | 0 | 291.022 | 292.7783 | +0.60% | 213.925 | 221.0251 |


## H17 · Capacity and sustained load

Pilot with 10,000 committed transactions at c=25. Redis grew by 428.442 bytes/tx and WAL by 0.00728488 MB/tx. Linear projection including initial memory for 315,000 transactions is 136,277,284 bytes (33.84% of 384 MiB). The 85% limit is 342,255,206.4 bytes. Capacity guard passed.

**LONG_HORIZON_VERIFIED (L1_RUNTIME)** for the standalone profiles below. Across 315,000 measured requests, 8 (0.0025%) returned transient degraded HTTP 200 responses, with zero HTTP 500 or HTTP 503. All 354,000 commits, including warmup, reconciled after drain.

### Smoke soak · L1_RUNTIME

Warmup 30 s, then 120 s at c=25, target 100 RPS. One connection per lane. Buckets group requests by start time. Latency percentiles cover successful requests only. Other includes transport and protocol errors.

| Period | 200 | 503 | 500 | Other | Degraded | Goodput/s | p50 ms | p95 ms | p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Warmup | 3000 | 0 | 0 | 0 | 0 | 99.9884 | 13.6483 | 18.4275 | 22.6916 |
| 0–30 s | 3000 | 0 | 0 | 0 | 0 | 100.0 | 13.6273 | 18.7549 | 23.9319 |
| 30–60 s | 3000 | 0 | 0 | 0 | 0 | 100.0 | 13.6541 | 18.812 | 22.6302 |
| 60–90 s | 3000 | 0 | 0 | 0 | 0 | 100.0 | 13.5572 | 18.3844 | 20.4353 |
| 90–120 s | 3000 | 0 | 0 | 0 | 0 | 100.0 | 13.4378 | 18.277 | 20.0855 |
| Measured | 12000 | 0 | 0 | 0 | 0 | 99.9958 | 13.5688 | 18.5794 | 21.3124 |

First to last bucket change in latency (%) · p50 -1.391, p95 -2.548, p99 -16.072

RSS is sorted across the three Uvicorn workers. Peaks are sampled, with each column taken independently.

| Sample | Low KiB | Middle KiB | High KiB | Redis bytes | AOF bytes | Pending |
| --- | --- | --- | --- | --- | --- | --- |
| Initial | 150932 | 151288 | 151324 | 1276792 | 0 | 0 |
| Peak | 162652 | 165692 | 176932 | 7363704 | 10723893 | 5 |
| Drained | 162640 | 165692 | 176932 | 7322760 | 10723893 | 0 |


### Long-horizon sustained and stress runs · L1_RUNTIME

The standalone Windows 11 Docker Desktop runs used revision `0010_outbox_pending_age`, named volumes `pg_disk` for PostgreSQL and `redis_disk` for Redis AOF, `fsync=on` and `synchronous_commit=on`. Both release images ran read-only as UID:GID `10001:10001`, with zero bind mounts and zero database host ports. The backend measured 382,420,063 bytes in both builds. The worker measured 119,535,698 bytes for the sustained profile and 119,535,695 bytes for the stress profile.

| Profile | Build project | Pilot project | Soak project | Leftovers per project (containers / volumes / networks) |
| --- | --- | --- | --- | --- |
| Sustained | `fraud-w2-5acd53fa0795479d` | `fraud-w2-076636de738b41f1` | `fraud-w2-64f352b0c1724a5b` | `[0, 0, 0]` |
| Stress | `fraud-w2-bc57a4e3f53e421f` | `fraud-w2-b0250d18f89448ae` | `fraud-w2-b420bc7cb30f433c` | `[0, 0, 0]` |

Each capacity pilot returned 10,000/10,000 HTTP 200 with zero HTTP 503, HTTP 500 or degraded responses. Both 315,000-transaction projections were below the guard of 85% of the 384 MiB Redis limit. Pilots ran in separate projects and are excluded from the soak totals.

| Pilot | Redis bytes/tx | WAL MB/tx | Projected Redis bytes at 315,000 tx | Redis limit used |
| --- | ---: | ---: | ---: | ---: |
| Sustained | 436.554 | 0.00721242 | 138,791,460 | 34.47% |
| Stress | 434.533 | 0.00722473 | 138,154,688 | 34.31% |

| Profile and phase | Duration | HTTP 200 | HTTP 503 / 500 / other | Degraded | Goodput (RPS) | p50 / p95 / p99 (ms) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Sustained (`c=25`, 100 target RPS) warmup | 300 s | 30,000/30,000 | 0 / 0 / 0 | 0 | 99.9978 | 13.4577 / 18.1877 / 20.7018 |
| Sustained measured | 1,800 s | 180,000/180,000 | 0 / 0 / 0 | 2 (0.0011%) | 99.9995 | 13.5269 / 18.2047 / 20.2554 |
| Stress (`c=50`, 150 target RPS) warmup | 60 s | 9,000/9,000 | 0 / 0 / 0 | 0 | 149.9744 | 14.3784 / 20.5504 / 27.8445 |
| Stress measured | 900 s | 135,000/135,000 | 0 / 0 / 0 | 6 (0.0044%) | 149.9987 | 15.3993 / 22.2249 / 30.8667 |

The measured full-feature rate was **99.9975%** (314,992/315,000). All eight transient fail-safe responses returned HTTP 200 with `X-Fraud-Degraded-Mode: true`. They occurred in sustained buckets 30 and 38, and stress buckets 4, 11, 17 (two responses), 27 and 29. The H17 verdict records completed long-horizon runs, observed error and degradation rates, and durable reconciliation. The harness's stricter automatic verdict requires zero degraded responses and at most 20% absolute p95 and p99 drift. These runs do not meet that automatic gate.

| Measured profile | 30 s buckets at target | p50 drift | p95 drift | p99 drift |
| --- | --- | ---: | ---: | ---: |
| Sustained | 60/60 at 100.0 RPS | +1.497% | +1.411% | +2.283% |
| Stress | 30/30 at 150.0 RPS | −1.797% | −11.780% | −36.583% |

Stress p99 improved from 37.7765 ms in cold bucket 0 to 23.9567 ms in final bucket 29. During the mid-run checkpoint and AOF rewrite window (buckets 15–22), bucket 15 peaked at p95 27.7844 ms and p99 61.6323 ms. By bucket 23, p95 and p99 returned to 19.8211 ms and 23.1631 ms.

| Resource | Sustained (198 samples) | Stress (90 samples) |
| --- | --- | --- |
| Initial worker RSS (KiB) | 150,568 / 150,960 / 151,220 | 150,500 / 150,980 / 151,276 |
| Highest worker RSS (KiB) | 203,232 | 199,252 |
| Drained worker RSS (KiB) | 198,788 / 199,332 / 203,216 | 196,672 / 197,336 / 199,236 |
| Redis initial / sampled peak / drained (bytes) | 1,276,792 / 82,073,384 / 81,950,552 (20.35% of limit) | 1,276,824 / 59,032,736 / 59,036,384 (14.66% of limit) |
| AOF sampled peak / drained (bytes) | 67,071,726 / 43,478,492 (auto-rewrite verified) | 66,686,167 / 54,878,443 |
| WAL growth (bytes) | 1,883,137,952 | 1,181,268,984 |
| Pending sampled peak / drained | 7 / 0 | 10 / 0 |

| Profile | Commits including warmup | Distinct keys | Predictions / outbox / projected / shadow, each | Reconciled |
| --- | ---: | ---: | ---: | ---: |
| `soak-c25-30m` | 210,000 | 210,000 | 210,000 | 100% |
| `soak-c50-15m` | 144,000 | 144,000 | 144,000 | 100% |
| Total | 354,000 | 354,000 | 354,000 | 100% |

### Standalone long runs

Run from the repository root outside the verification session. Keep separate JSON files for the two profiles. Stop after any nonzero exit. Each profile repeats the pilot.

```powershell
foreach ($run in @(@(25,1800,100,300),@(50,900,150,60))) {
    $m = Join-Path ([IO.Path]::GetTempPath()) ('soak-' + [guid]::NewGuid() + '.json')
    Write-Output $m
    uv run --frozen --all-groups python scripts/benchmark_soak.py --build --out-json $m
    if ($LASTEXITCODE) { throw 'Build failed' }
    uv run --frozen --all-groups python scripts/benchmark_soak.py --pilot-txs 10000 --out-json $m
    if ($LASTEXITCODE) { throw 'Pilot failed' }
    uv run --frozen --all-groups python scripts/benchmark_soak.py --concurrency $run[0] --duration-sec $run[1] --target-rps $run[2] --warmup-sec $run[3] --out-json $m
    if ($LASTEXITCODE) { throw 'Soak blocked or failed' }
}
```

## H18–H20 · Defensive recovery and integrity

| Scenario | Primary 200 | 503 | All 500 | Other | Observation | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| h18 | 1000 | 0 | 0 | 0 | 1000/1000 matching card histories, 70/70 byte-identical retries | PASS |
| h19 | 502 | 0 | 0 | 0 | ZCARD 500. 501 features [500.0, 500.0, 500.0, 500.0] vs SQL 500, 502 features [501.0, 501.0, 501.0, 501.0] vs SQL 501 | PASS |
| h20a | 48 | 0 | 0 | 0 | 10.081 s pause, 48/48 degraded. velocity_open × 4 → velocity_half_open × 4 → velocity_recovered × 2. Recovery 80/80 OK (8 degraded), final 0/36 degraded. AOF 106,901 bytes. Open/half-open/recovered before and after unpause 4/2/0 and 0/2/2. Connection: close, final opens 0. No PID in breaker logs. | PASS |
| h20b | 48 | 0 | 0 | 0 | 15.0 s offline, backlog 48, offsets [committed, end] [[49, 49]] | PASS |
| h20c-relay | 48 | 0 | 0 | 0 | 15.0 s offline, backlog 48, offsets [committed, end] [[49, 49]] | PASS |
| h20c-consumer | 48 | 0 | 0 | 0 | 15.001 s offline, backlog 48, offsets [committed, end] [[97, 97]] | PASS |

H18 delays event time for 10% of requests by 1–120 seconds. SQL checks count and amount in the prior hour and day using only earlier commits with strictly earlier timestamps. Fifty serial retries and twenty concurrent retries of one key are additional to primary requests.

H19 sends 500 distinct cards on one device, then checks the boundary and a second probe above the cap. Both count and distinct-card features must equal SQL history even when Redis stores only 500 members.

H20-A checks X-Fraud-Degraded-Mode and the ordered breaker log sequence across the backend. Without PID fields, fresh connections test service recovery without proving individual worker coverage. H20-B pauses Redpanda. H20-C restarts the relay and consumer separately. Backlog measures unpublished rows for broker and relay, unconsumed rows for the sink. Offset checks use scored-sink-v1 without joining the subscription.

## Post-drain reconciliation · L1_RUNTIME

Counts are cumulative within each stack, including warmups. Only the streaming stack runs the relay and sink. Matched events require event_id = transaction_id = transactions.id. Business deduplication does not imply exactly-once broker delivery.

| Stage | Tx | Keys | Predictions | Outbox | Projected | Shadow | Published | Consumed | Matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| disk25 | 170 | 170 | 170 | 170 | 170 | 170 | – | – | – |
| disk50 | 323 | 323 | 323 | 323 | 323 | 323 | – | – | – |
| pilot | 10000 | 10000 | 10000 | 10000 | 10000 | 10000 | – | – | – |
| soak | 15000 | 15000 | 15000 | 15000 | 15000 | 15000 | – | – | – |
| soak-c25-30m | 210000 | 210000 | 210000 | 210000 | 210000 | 210000 | – | – | – |
| soak-c50-15m | 144000 | 144000 | 144000 | 144000 | 144000 | 144000 | – | – | – |
| h18 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | – | – | – |
| h19 | 1502 | 1502 | 1502 | 1502 | 1502 | 1502 | – | – | – |
| h20a | 164 | 164 | 164 | 164 | 164 | 164 | – | – | – |
| h20b | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 |
| h20c-relay | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 |
| h20c-consumer | 97 | 97 | 97 | 97 | 97 | 97 | 97 | 97 | 97 |


## Evidence limits

Isolated `0010` index DML overhead and per-PID `H20-A` breaker recovery remain `NOT_VERIFIED`.

Local Docker evidence covers the measured intervals only. The ML Test Score audit reports 3.0 overall (Model 2 = 0, Model 4 = 0.5, Model 6 = 1.0). All five production observation gaps remain NOT_VERIFIED. These drills provide no production duration or label evidence.
