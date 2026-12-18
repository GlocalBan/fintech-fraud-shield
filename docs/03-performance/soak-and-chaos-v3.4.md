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

**PARTIAL / SMOKE_VERIFIED** · Long-Horizon NOT_VERIFIED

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
| h18 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | – | – | – |
| h19 | 1502 | 1502 | 1502 | 1502 | 1502 | 1502 | – | – | – |
| h20a | 164 | 164 | 164 | 164 | 164 | 164 | – | – | – |
| h20b | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 |
| h20c-relay | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 | 49 |
| h20c-consumer | 97 | 97 | 97 | 97 | 97 | 97 | 97 | 97 | 97 |


## Evidence limits

Local Docker evidence covers the measured intervals only. The ML Test Score audit reports 3.0 overall (Model 2 = 0, Model 4 = 0.5, Model 6 = 1.0). All five production observation gaps remain NOT_VERIFIED. These drills provide no production duration or label evidence.
