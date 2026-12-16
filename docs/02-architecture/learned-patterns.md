# Learned patterns · WAVE_03 through PR-15

## v2.2.1 · Apply the same guard to control-plane reads and writes

The Cross-Family Cold Audit found that Rules lacked the token check used for promotion and rollback. [PR-15](../../CHANGELOG.md) closed the P0 by sharing one guard across all four routes. Test missing, empty, wrong and repeated headers before checking an authorized write and readback. Verify that a rejected write leaves both the database and configuration cache untouched.

The [sequential benchmark](../../scripts/benchmark_latency.py) needs the token for rule setup only. Keep scoring requests free of admin credentials. Verify both the strict [release configuration](../../infra/docker-compose.release.yml) and local operation with no token configured.

## WAVE_12 · Verify the decision end to end

- **Measure the deployed pair.** Validate both artifact digests, log both model IDs, check that active and shadow share one feature array and compare the projected model to its native reference. The [release ADR](adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) records the deployment boundary.
- **Bound stale configuration.** A digest derived from committed state survives Redis key loss. Use SETNX for recovery, publish after commit on changes and cap local reuse at five seconds. Test cache loss separately from an unavailable Redis server.
- **Account for waiting.** Mean exclusive request intervals add up. Independent medians and nested connection timers do not. At c=50 the measured routing reduction coexisted with longer connection holds and commits. See the [phase tables](../03-performance/latency-benchmark-report.md).
- **Separate calibration from selection.** Train each neural fold only on its own past. With TriONNX the high-amount bias approached one while cost increased in every time window. Report losses by action and amount alongside ranking and calibration.
- **Use observed outcomes.** [Selective IPS](../../ml/src/label_maturity.py) excludes BLOCK in every mode. The IPS mode requires observed mature APPROVE or REVIEW labels and externally supplied authorization propensities. Use `min(20, 1 / max(0.05, p))` and normalize to the observed sample count. In the [controlled cohort](../../tests/test_final_v22.py), 80 of 200 rows were censored. The observed prevalence was 15% and the weighted estimate recovered the known 25%. This depends on overlap and valid propensities. Clipping can bias the estimate and cannot recover a stratum with no observed outcomes.
- **Respect observation time.** Even under immediate labels, recalibration from W3 increased W4 loss by USD 242.134. Under 30-day PSMT there was no eligible adjacent-window update. Leave the active policy unchanged.

## Earlier waves

## [LEARNED_PATTERN: Amount-Weighted-Tail-Overfit]

### Amount-Weighted-Train-Unweighted-Calibration

Normalize the capped log-amount weights on Train. Fit calibration on earlier unweighted Validation data and compare policies on a later embargoed window. This preserves the interpretation of a probability used in an amount-dependent loss. The two-slice fit moved the high-amount bias ratio from 0.795506 to 1.119126 relative to v1.2. High-amount loss still increased by USD 768.800. This reversal is consistent with sensitivity to the tail and temporal change. It does not prove a unique cause. Check all four slices and compare the locked winner on forward data. The [v2.1 model card](../04-ml-reports/model-card.md) records the hold.

## [LEARNED_PATTERN: Profile-First-Coarse-Lock-Removal]

### No-Coarse-Entity-Lock-In-Hot-Path

For the [25-client profile](../03-performance/latency-benchmark-report.md), 24 clients waited on the same advisory lock. Requiring every card on a popular device or email domain to wait for unrelated commits dominates latency. Serialize per card because the read and subsequent committed projection span two Lua calls. Keep uniqueness in PostgreSQL, scope duplicate recovery to a SAVEPOINT and check for missing projection before scoring. Lua materializes committed edges atomically. The [concurrency test](../../tests/test_hot_path.py) pauses one leader and observes all 24 other cards finish on the same device and email key. A following transaction must see all 25 prior edges.

A generated SQL alias can repeat the function name. Match a word boundary and opening parenthesis, then count invocations per statement and across the request. SQLAlchemy can also require explicit values for Python defaults inside a reused CTE. Generating the review UUID in PostgreSQL makes each case independent of statement reuse.

The v2.0 SELECT included exact graph aggregation on every score. After PR-13, the normal SELECT checks cardinality, pending projection, rules and model revision. A cap signal and an incomplete or saturated range trigger the exact fallback. Other phases can take longer once requests run concurrently. Compare throughput, latency, degradation and durable projection counts together.


## WAVE_10 · Keep history semantics independent of storage limits

At a shared timestamp, a new edge must leave all strictly earlier visits visible to sibling requests. Retain transaction edges and deduplicate after the time filter. A bounded cache cannot recover discarded evidence. Compare the relevant counts against committed history and use the database aggregates at saturation. See [ADR-006](adr/ADR-006-v2-entity-graph-venn-abers-multiworker.md).

## WAVE_10 · Check loss by slice before interpreting a bias improvement

In the highest amount band, the IEEE-CIS bias ratio moved from 0.795506 to 0.805398, yet loss rose by USD 970.012. Calibration at the group mean does not determine which transactions cross an action threshold. Evaluate paired realized costs and keep the Validation selection fixed. Publish interval widths separately when another calibrator wins.

## WAVE_10 · Verify counters against durable outcomes

A successful scrape can still reflect only one process. In the disk test, three process files contributed to a total of 680 observations. Check request and histogram counts against the known input including warmups. In production, retries can raise the number of responses above the number of unique transactions. Connection headroom improved with three workers while throughput fell. Profile shared entity lock waits before adding more processes.

## [LEARNED_PATTERN: Cost-Matrix-Dominance-Hold]

The historical [v1.0 cost matrix](../../contracts/decision-policy.json) priced a legitimate review at USD 5 and a legitimate block at USD 25. Both actions prevented the entire fraud loss in that simulation, so blocking had no cost advantage over review. Policy v1.1 accounts for missed fraud during review. LightGBM ranked ahead of logistic regression on PR-AUC, yet its policy cost USD 26,593.50 more on the same holdout. The original promotion was held pending a revised cost model. See the [model card](../04-ml-reports/model-card.md).

## [LEARNED_PATTERN: Pool-Safe-ACID-and-Savepoint]

Each task owns its AsyncSession. Resolve expected conflicts with atomic inserts. If catching IntegrityError, roll back the failed unit with a SAVEPOINT before reusing the transaction. The scoring transaction commits the prediction, optional review case and replay payload together. A later transaction marks Redis projection, leaving pool isolation unchanged. The [ACID drills](../../tests/test_scoring_acid_and_locks.py) cover concurrent retries, stale versions and injected failures.

## [LEARNED_PATTERN: Outbox-Cursor-Separation]

Redis owns `projected`. Only the relay advances `published`. A bounded ordered scan locks pending rows with `FOR UPDATE SKIP LOCKED`. An ACK followed by SQL rollback can replay the whole batch. Restart failed workers against the same database and Kafka group. The relay uses `card_uid` as Kafka key and the transaction UUID as `event_id`. Concurrent relays can reorder delivery, so drift uses the original scoring-time vector stored locally.

The consumer writes only to `consumed_scoring_events`. With two unique indexes, targeting only `event_id` allowed a concurrent `transaction_id` violation in the live drill. Untargeted `ON CONFLICT DO NOTHING` handles both. Process offsets serially in each worker and commit the specific partition's next offset after SQL commit. A crash between commits causes harmless redelivery. Investigate malformed events before restarting, since their offsets remain uncommitted.

The [live drill](../../tests/test_stream_replay.py) injects lost acknowledgement after a real produce. Two groups each read 41 records for 40 scores. The downstream table retains 40 rows. This verifies deduplicated sink effects with at-least-once transport.

## [LEARNED_PATTERN: Drift-Monitoring-Under-Hold]

Use the [drift report](../04-ml-reports/drift-report.md) to inspect schema and missingness, card/device velocity, and reference-decile PSI on log1p(amount). SciPy supplies the two-sided monetary KS p-value and descriptive KS distances. Repeated entities and a small synthetic sample limit inference. Score drift is informational only while `HOLD_MODEL_PROMOTION` is active. No metric promotes a model or alters thresholds.

The separate ML monitoring process reads up to 10,000 latest sink events joined to local prediction snapshots. It rejects missing pre-migration vectors, mismatched schemas and model windows that do not match the packed Champion. Supply an appropriate baseline before monitoring another version. Keep `observed_label` and `label_observed_at` null until the v1.1 outcome is observed. Never treat a pending label as a negative.

## [LEARNED_PATTERN: Claim-Lease-Ack-No-Network-In-DB-Tx]

Holding an outbox lock through a delayed ACK also blocks the Redis projection update on the same row. Claim an ordered batch with SKIP LOCKED, commit a unique token and expiry, then return the connection before publishing. Confirm only the ACKed prefix and immediately release the remainder. Both updates require the original token. A newer claimant fences a stalled worker. A crash before confirmation can still duplicate Kafka records, so retain atomic consumer deduplication.

The [lease drill](../../tests/test_db_schema_and_migrations.py) times an actual concurrent UPDATE during a 400 ms delay, interrupts send six of ten, then reclaims expired leases and checks both stale updates.

## [LEARNED_PATTERN: Container-Parity-Worker-Isolation]

A development environment with all dependency groups can hide missing runtime imports. Build the streaming image with serving and stream dependencies and execute both entrypoints in their own non-root, read-only containers. The separate ML process now uses SciPy for the amount KS test. Evidently remains in the locked drift dependency group. Release startup requires an admin token. Validate the rendered configuration with synthetic credentials and test a missing token separately.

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

## [LEARNED_PATTERN: Lagrangian-Queue-Counterfactual-Snapshot]

For WAVE_09, let A be the transaction amount in USD and λ the nonnegative queue price read before scoring. The v1.1 expected losses are `pA` for APPROVE, `4 + λ + (1 − p) + 0.2pA` for REVIEW and `25(1 − p)` for BLOCK. The lower REVIEW boundary `(5 + λ)/(1 + 0.8A)` increases with λ. The upper boundary `(20 − λ)/(24 + 0.2A)` decreases. Once they cross, choose between APPROVE and BLOCK at `25/(25 + A)`. Rules and the degraded-mode guard still take precedence.

The existing [Lua script](../../backend/app/feature_store/sliding_window.lua) reads the price with velocity features. After SQL commit, projection updates the shared rate and price atomically with the final action. For the defaults, `rate ← 0.9 rate + 0.1 I(REVIEW)` and `λ ← clip(λ + 0.25 (rate − 0.20), 0, 15)`. A receipt fences duplicate projection. Concurrent requests can observe the same price, so the target guides feedback and can be exceeded. A forced REVIEW still counts toward the rate.

Migration `0006` stores the **price used** and `effective_review_ops_cost` in both `fraud_predictions` and `scoring_outbox`. The relay includes them in event metadata. Existing rows and OPEN fallback use 0 and 4 USD. Replay the frozen probability, amount and price through [the policy](../../shared/decision_policy.py), then reapply the saved rule and guard. Changing only λ estimates the effect on a single decision. Replaying an entire alternative queue trajectory would require recomputing feedback in projection order.

## [LEARNED_PATTERN: OT-PSMT-Causal-Label-Maturity]

[Label maturity](../../ml/src/label_maturity.py) measures age from Order Time (`transactions.tx_timestamp`). Only scores and sink records available by the UTC reference time enter the cohort. Keep the original feature vector. Ignore labels observed after the cutoff. At 30 days, unresolved transactions become negatives under the settlement assumption. Check the empirical tail before adopting that horizon on another population.

For `strict_cohort`, wait for maturity for both classes. For `inverse_maturity_weighted`, let n be the number of mature orders and k the mature positives. Estimate F from their k observed delays. An early confirmed positive of age a receives raw weight `u = 1/max(F(a), 1/k)`. Set `s = k/(k + Σu)`, summing only over early positives.

| Sample | Weight |
| --- | ---: |
| Mature negative | 1 |
| Mature positive | s |
| Early confirmed positive | s × u |
| Other immature order | Excluded |

Total positive weight stays k and total weight stays n. When k is zero, quarantine all early positives. Preserving k/n does not guarantee calibration by amount or correct a change in the underlying fraud rate. Rebuild the CDF inside each time split using its own cutoff.

## [LEARNED_PATTERN: Always-Valid-Shadow-mSPRT]

[Shadow evaluation](../../ml/src/shadow_msprt.py) follows the sequential mixture approach of [Johari et al. (2017)](https://doi.org/10.1145/3097983.3097992) with a one-sided half-normal mixture and a bounded-loss confidence sequence following [Howard et al.](https://arxiv.org/abs/1810.08240). Specify one version pair, horizon, prior and significance level before looking. Include complete pairs in order of availability, breaking ties by transaction ID. Availability is the latest of maturity, consumption and both prediction timestamps. Freeze the label at OT + PSMT for each pair. Do not select early positives for this test.

Compute savings d as realized v1.1 Champion loss minus Challenger loss. Apply the saved queue price to action selection only. Before revealing a label, the two possible outcomes give savings d₀ and d₁. With `S = Σd`, `V = Σ((d₁ − d₀)/2)²`, `ρ = 1/τ²` and `z = S/√(V + ρ)`, the mixture is `Λ = 2Φ(z) exp(z²/2)/√(1 + V/ρ)`. The test uses `min(1, 1/Λ)`. Solve `Λ(S − n·b, V) = 1/α` for the time-uniform lower bound b in USD per transaction.

The no-gain null requires nonpositive conditional expected savings with actions and amount fixed before observing each label. The bounded increment gives a Hoeffding variance proxy for each exponential test. Continuous monitoring assumes an immutable stream of eligible pairs. Backfills that change earlier looks, selection on outcomes and testing multiple pairs require a fresh design. The default `τ² = 0.0025` controls the tilt scale. Only `n ≥ 50`, `p < 0.05` and `b > 0` together yield `PROMOTE_READY`. The evaluator makes no registry writes. Promotion requires a separate admin action.
