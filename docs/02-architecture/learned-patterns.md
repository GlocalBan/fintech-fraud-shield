# Learned patterns · WAVE_03 to WAVE_07.5

## [LEARNED_PATTERN: Cost-Matrix-Dominance-Hold]

The [policy](../../contracts/decision-policy.json) prices a legitimate review at USD 5 and a legitimate block at USD 25. Both prevent the entire fraud loss in this simulation. Blocking therefore has no cost advantage over review. LightGBM ranked ahead of logistic regression on PR-AUC, yet its policy cost USD 26,593.50 more on the same holdout. Keep promotion on HOLD until independent financial validation with new observations and realistic review capacity. See the [model card](../04-ml-reports/model-card.md).

## [LEARNED_PATTERN: Pool-Safe-ACID-and-Savepoint]

Each task owns its AsyncSession. Resolve expected conflicts with atomic inserts. If catching IntegrityError, roll back the failed unit with a SAVEPOINT before reusing the transaction. The scoring transaction commits the prediction, optional review case and replay payload together. A later transaction marks Redis projection, leaving pool isolation unchanged. The [ACID drills](../../tests/test_scoring_acid_and_locks.py) cover concurrent retries, stale versions and injected failures.

## [LEARNED_PATTERN: Outbox-Cursor-Separation]

Redis owns `projected`. Only the relay advances `published`. A bounded ordered scan locks pending rows with `FOR UPDATE SKIP LOCKED`. An ACK followed by SQL rollback can replay the whole batch. Restart failed workers against the same database and Kafka group. The relay uses `card_uid` as Kafka key and the transaction UUID as `event_id`. Concurrent relays can reorder delivery, so drift uses the original scoring-time vector stored locally.

The consumer writes only to `consumed_scoring_events`. With two unique indexes, targeting only `event_id` allowed a concurrent `transaction_id` violation in the live drill. Untargeted `ON CONFLICT DO NOTHING` handles both. Process offsets serially in each worker and commit the specific partition's next offset after SQL commit. A crash between commits causes harmless redelivery. Investigate malformed events before restarting, since their offsets remain uncommitted.

The [live drill](../../tests/test_stream_replay.py) injects lost acknowledgement after a real produce. Two groups each read 41 records for 40 scores. The downstream table retains 40 rows. This verifies deduplicated sink effects with at-least-once transport.

## [LEARNED_PATTERN: Drift-Monitoring-Under-Hold]

Use the [drift report](../04-ml-reports/drift-report.md) to inspect schema and missingness, card/device velocity, and reference-decile PSI on log1p(amount). Evidently supplies the monetary KS p-value. SciPy supplies descriptive KS distances. Repeated entities and a small synthetic sample limit inference. Score drift is informational only while HOLD is active. No metric promotes a model or alters thresholds.

The worker reads up to 10,000 latest sink events joined to local prediction snapshots. It rejects missing pre-migration vectors, mismatched schemas and model windows that do not match the packed Champion. Supply an appropriate baseline before monitoring another version. Keep `observed_label` and `label_observed_at` null until the v1.1 outcome is observed. Never treat a pending label as a negative.

## [LEARNED_PATTERN: Claim-Lease-Ack-No-Network-In-DB-Tx]

Holding an outbox lock through a delayed ACK also blocks the Redis projection update on the same row. Claim an ordered batch with SKIP LOCKED, commit a unique token and expiry, then return the connection before publishing. Confirm only the ACKed prefix and immediately release the remainder. Both updates require the original token. A newer claimant fences a stalled worker. A crash before confirmation can still duplicate Kafka records, so retain atomic consumer deduplication.

The [lease drill](../../tests/test_db_schema_and_migrations.py) times an actual concurrent UPDATE during a 400 ms delay, interrupts send six of ten, then reclaims expired leases and checks both stale updates.

## [LEARNED_PATTERN: Container-Parity-Worker-Isolation]

A development environment with all dependency groups can hide missing runtime imports. Build the streaming image with serving and stream dependencies and execute both entrypoints in their own non-root, read-only containers. Keep Evidently in the separate drift environment. Release startup requires an admin token. Validate the rendered configuration with synthetic credentials and test a missing token separately.

## [LEARNED_PATTERN: Float64-Drift-Identity-Invariant]

Rounding log1p with different precisions can separate identical amounts across quantile boundaries. Verify the reference checksum, unit, feature order, schema and dtype before measurement. Normalize both inputs to float64 before transforming them. Convert only the ONNX input to float32. The [identity tests](../../tests/test_drift_monitor.py) require PSI within 1e-12 of zero and an exact KS p-value of 1 for a constant sample and the full holdout. A checksum detects mismatched bytes. Keep the manifest under the same trusted artifact controls as the model.

## [LEARNED_PATTERN: Amount-Aware-Slice-Calibrated-Policy-v1-1]

Check for dominated actions algebraically before optimizing thresholds. Share the conditional loss formulas and test both directions of monotonicity. An exact crossover can fall between two cent amounts. A coarse grid will miss the first narrow REVIEW interval.

Freeze model roles, action limits and calibration choices before scoring. Fit on early Validation, compare on later Validation after embargo, then lock all datasets together. Compare action costs under the same assumptions. Inspect bias by exposure because global ECE can hide underprediction on large transactions. Report card-level precision only where an entity proxy exists.

Keep the internal policy audit with the existing outbox write. Strip it from replay and broker payloads. Test shadow predictions with a different probability, and measure the synchronous SQL count independently of the asynchronous worker. See [ADR-005](adr/ADR-005-amount-aware-decision-policy-v1-1.md).

## [LEARNED_PATTERN: Hot-Path-RoundTrip-And-Local-WAL-Isolation]

Measure client latency and nested phases separately. A count of application SQL statements misses driver checkout pings. A warm model snapshot can share the history query's PostgreSQL revision check and still catch changes from another replica. Invalidate only after the admin transaction commits.

Keep the financial transaction durable. Only advance Redis after commit, then mark the projection before scheduling a second writer to the same outbox row. A retry can repair a missing marker. Here both commits stay synchronous. Prove the setting inside TX1 and check fault injection, duplicate races and stream replay before accepting a speedup.

Measure the release network and host ASGI separately. Release tmpfs cannot establish persistent-disk WAL latency. Record all runs, including regressions. See the [phase report](../03-performance/latency-benchmark-report.md).

## [LEARNED_PATTERN: Circuit-Breaker-Degraded-Mode]

Budget the complete Redis operation. A process-local circuit admits one probe after cooldown and ignores late completions from previous generations. Persist a degraded decision in the TX1 audit and leave its projection pending. If the read succeeded and only the post-commit write fails, preserve the committed decision and mark the projection failure separately. A retry must never create another financial row.

HTTP 200 can hide missing features or lost shadow work. Report degraded headers, projection debt, shadow completeness and DB connection pressure together. A short load ramp can remain in OPEN across levels. Record the timeout and verify recovery on an affected card. WAVE_07 used 15 ms. See [disk-WAL evidence](../03-performance/latency-benchmark-report.md).

## [LEARNED_PATTERN: Amount-Weighted-Slice-Calibration]

Recreate the baseline mapping on early Validation before comparing it on later Validation. A mapping refit on the entire Validation split has already seen those labels. Freeze the full calibration grid, weights and parent-model hashes before scoring. Compare slice calibration and financial cost separately. An improvement in the former can increase the latter. Report the chosen component explanation scope and monitor against an earlier reference with equal-duration windows.

## WAVE_07.5 · Redis deadlines and pool headroom

A scheduled timeout can include unrelated HTTP and SQL work on the same event loop. One private loop now owns Redis connections, deadlines and breaker transitions. Preconnect up to the API pool budget, run CPU scoring in threads and keep AsyncSession access in the requesting coroutine. The DB limit of 40 applies to a single API process. Sampled peak was 26 with 25 clients. At 10 clients the previous run had degraded below its pool limit, so these measurements cannot isolate the effect of increasing pool size.

Observe CLOSED before each batch. A replay of an unprojected key can trigger the fifth failed operation without creating another transaction. After cooldown, a single probe repairs history on the affected card. A healthy stress run must have full projection, shadow and identity counts.

## WAVE_07.5 · Model identity and interpretation

A new blend changes the model identity even when its underlying graphs are unchanged. Match the original seed pair under the same transaction-scoped lock as promotion. Retire the previous rows and create a rollback version for the original LightGBM URI. Its prediction and explanation use the single-model path. Historical rows protect the operator's choice across restarts.

Rank the weighted sum of component explanations. Combining only the top three reasons per component could discard a feature important to both. These are raw model contributions. Calibration and policy overrides are separate from the attribution vector. See the [selection record](../04-ml-reports/model-card.md).
