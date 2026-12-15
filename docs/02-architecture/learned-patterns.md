# Learned patterns · WAVE_03 to WAVE_05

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
