# Changelog

## [3.4.0] - 2026-12-18

### Infrastructure & Reliability (v3.4 · L1_RUNTIME and L2_TEST_PROOF)

- **H16 · L2_TEST_PROOF.** Alembic head `0010_outbox_pending_age` adds a partial index on `created_at` for unprojected rows. The `PENDING_AGE` query used 3 shared buffers instead of 2,010 (−99.85%) on the seeded outbox. Upgrade and downgrade between `0009` and `0010` preserved existing rows and legacy reads and writes.
- **Packaged release · L1_RUNTIME.** Rebuilt images measured 382,420,063 bytes for the backend (<400 MB) and 119,535,695–119,535,698 bytes for the worker (<150 MB). Both ran as UID `10001` with read-only root filesystems and zero bind mounts.
- **H17 · L1_RUNTIME.** `LONG_HORIZON_VERIFIED` for the disk-backed soak profiles at `c=25` (30 min at 100 RPS) and `c=50` (15 min at 150 RPS). Both returned zero HTTP 500 and 503. Eight of 315,000 measured HTTP 200 responses used transient fail-safe degradation. After drain, all 354,000 commits, including warmup, matched their projections and shadow predictions.
- **H18–H20 · L1_RUNTIME.** Live drills verified late-arrival history, idempotent replay, saturated-device SQL fallback, service recovery after a Redis pause, and broker and worker catch-up. Isolated index DML overhead and per-PID breaker recovery remain `NOT_VERIFIED`. See the [v3.4 release verification report](docs/03-performance/soak-and-chaos-v3.4.md).

### Offline ML Research (v3.1–v3.3 · L2_TEST_PROOF)

The studies leave the `v3.0.0` (`4e8cb3b`) online serving baseline and the `v1.2.0 DualONNX-1D` Champion unchanged. They provide offline test evidence. ML Test Score remains 3.0, with 5/5 Production Observation Gaps `NOT_VERIFIED`.

- **v3.1.** Delayed-feedback simulation covers censoring, queue control, drift sensitivity, review capacity, and research refits. H1, H2 and H4 passed. H5 passed its exploratory criterion, with two of three nonzero-age loss intervals crossing zero. H3 was `FALSIFIED`. See [Closed-loop delayed feedback](docs/04-ml-reports/closed-loop-simulator-v3.1.md).
- **v3.2.** Contextual exploration and delayed-label retraining cover budget limits, policy learning and sequential monitoring. H7 and H10 passed their offline criteria. H6, H8 and H9 had `INSUFFICIENT_EVIDENCE`. See [Contextual exploration and retraining](docs/04-ml-reports/contextual-exploration-v3.2.md).
- **v3.3.** Decision-focused learning and causal graph tests cover tail cost, event-time graph parity, robustness, calibration and slice regressions. H12 and H15 passed. H13 was `FALSIFIED`. H11 and H14 had `INSUFFICIENT_EVIDENCE`. See [Decision-focused learning and causal graph stress tests](docs/04-ml-reports/dfl-causal-graph-v3.3.md).

## [3.0.0] - 2026-12-17
> **Release Waiver:** `11/11` WAVE_16 audit findings closed (`0 P0/P1/P2`), `207/207` tests passing (`0` warnings), Champion `v1.2.0` unchanged (`HOLD_MODEL_PROMOTION` for `v2.2.0`). Performance note: at `c=50`, `G-01` caps 3 workers at `48` floor slots (`56/450` `HTTP 503`, `291.022` `200`-goodput RPS, `+3.28%` vs `PR-16`, `p95 -15.18 ms`); `c=25` median `259.550` RPS (`-8.87%` vs `PR-16`, `0` errors).
Addressed all 11 findings from WAVE_16 Fresh-Session Read-Only Cold Audit (Codex) + Cross-Family Code Review (Gemini).

- **F01–F03.** Apply migration 0009 before updating writers and relays. Keep trace and Chronon metadata in dedicated outbox columns for v2.2.1 replay and publish compatibility. Use pre-exploration decisions for mSPRT. Verify the worker distribution allowlist and forbidden module imports.
- **F04–F06.** Retry projection updates separately, count only failed IDs, preserve degraded state on recovery and sweep rows pending for over five seconds. Cap inline repairs at five per request.
- **F07–F08.** Reject unsupported target actions in OPE and require exact slice loss and calibration residual assertions in the [ML Test Score](docs/04-ml-reports/ml-test-score-v3.md).
- **F09–F10.** Check PostgreSQL durability at startup. Set `FRAUD_EXPLORATION_RATE=0.0` and recreate the backend to disable exploration.
- **G-01.** Keep the admission limit low under sustained load. The [three-run benchmark](docs/03-performance/latency-benchmark-report.md) still fails the zero-error gate at c=50 with 56 admission rejections in 450 timed requests. Median successful throughput at c=25 fell 8.87% against PR-16.

## [Unreleased] · PR-17 · WAVE_15 · Bounded exploration and monitoring

- Migrate to 0008 and provision a separate `FRAUD_EXPLORATION_SALT` before release. Route 3% of eligible model blocks up to USD 150 to review. Keep hard rules binding and record propensities in TX1.
- Keep 16-feature snapshots private, strip internal Kafka fields and measure pre-exploration disagreement asynchronously. Check online/offline skew on a disposable release stack.
- Add offline DR, CUPED, group sequential boundaries and [seven drift diagnostics](docs/04-ml-reports/drift-report.md). The [28-check inventory](docs/04-ml-reports/ml-test-score-v3.md) separates local evidence from production gaps. The 6.5 target and throughput non-regression remain unverified.

## [Unreleased] · PR-16 · WAVE_14 · Systems v3.0 Core

- Commit scoring in TX1 and acknowledge projections in bounded, ordered UNNEST batches. Keep PostgreSQL durability and the card lock. Apply migration 0007 before rolling out epoch-aware writers.
- Check configuration epochs in the existing PostgreSQL and Redis reads. Limit scoring concurrency per worker, return 503 with Retry-After under pressure and pace relay publication.
- Propagate W3C trace context through the outbox, Kafka headers and consumer log. Build a dedicated 119,535,279-byte worker. Require admin credentials by default and publish [OpenAPI 1.1.0](contracts/openapi.yaml).
- Keep the v1.2.0 Champion and v2.2.0 shadow. [Release measurements](docs/03-performance/latency-benchmark-report.md) show 26.511 ms worst host REVIEW p95 and 281.782 median RPS at c=50. The 313 RPS target remains open.

## v2.2.1 · PR-15 · Rules authorization

**GO_FINAL_LOCK · 0 P0** after the Cross-Family Cold Audit fix. The [model decision](backend/app/ml/release.json) remains `HOLD_MODEL_PROMOTION`. DualONNX v1.2.0 is active and TriONNX v2.2.0 runs in shadow.

- Require the same configured `X-Admin-Token` for listing and updating rules as for model promotion and rollback. Send it only during rule setup in the sequential benchmark.
- Verify 172/172 tests with zero warnings and a 382,362,299-byte backend. The [release smoke test results](docs/03-performance/latency-benchmark-report.md) cover Rules authorization. Throughput and latency measurements remain those of v2.2.0.
- Document the overlap requirement for selective IPS and remove the obsolete drift library warning filter.

## v2.2.0 · PR-14 · WAVE_12 · Projected Champion and rolling ensemble

- Keep DualONNX-1D v1.2 active via a verified 16 → 12 projection and serve TriONNX v2.2 as asynchronous shadow on the same 16-column input. Check both private bundles against the [manifest](backend/app/ml/release.json). [ADR-007](docs/02-architecture/adr/ADR-007-v2-2-projection-token-cache-and-rolling-ensemble.md) covers the Redis namespace change and coordinated rollback.
- Read the PostgreSQL-derived configuration token with the Redis feature snapshot. Limit local reuse to five seconds. Recover missing tokens with SETNX. Narrow the transaction to a claim and dependent writes. Warm scoring uses three SQL statements, two EVALSHA calls and one advisory lock.
- Select TriONNX 40/40/20 with Smooth calibration across three embargoed folds. [`HOLD_MODEL_PROMOTION`](docs/04-ml-reports/model-card.md) despite 7/7 component checks. Loss rose by USD 7,948.196, with increases in all four windows.
- Exclude blocked authorizations from training cohorts, support bounded IPS and report [realized calibration](docs/04-ml-reports/drift-report.md). Use SciPy directly for the two-sided amount KS test. The W3 fit raised W4 loss by USD 242.134 under immediate labels. A 30-day wait left no eligible adjacent-window fit.
- Measure [Disk-WAL](docs/03-performance/latency-benchmark-report.md) at 267.336 / 257.496 requests/s for 25 / 50 clients. Verify 680 projected and shadow rows, 18/18 sequential SLA cells, Redis recovery and a 382,362,281-byte backend. The full regression suite passed all 170 tests.

## v2.1.0 · PR-13 · WAVE_11 · Scoring concurrency and calibration

- `HOLD_MODEL_PROMOTION` retains the v1.2.0 production Champion. The [locked candidate](docs/04-ml-reports/model-card.md) passed all seven component checks and raised realized loss by USD 3,535.126. Paired mSPRT reported KEEP_CHAMPION. The v2.0 evaluation bundle and its drift reference remain unchanged.
- Remove shared device and email advisory locks. Keep one card lock, replay duplicates under a SAVEPOINT and query exact overflow aggregates only on a Redis capacity signal. Reuse parameterized statements, generate review UUIDs in PostgreSQL and clear the metrics shards before starting workers.
- Keep three workers with a 72-connection budget. The final [disk run](docs/03-performance/latency-benchmark-report.md) reached 264.136 RPS at 25 clients and 226.466 at 50. All 680 projections and shadows completed. The two-worker trial missed two projections. All 18 sequential p95 checks passed.

## v2.0.0 · PR-12 · WAVE_10 · Entity history and multi-worker serving

- Extend the feature vector to 16 columns and reject v1 bundles. Use bounded transaction edges, exact distinct counts and committed aggregates at saturation. Preserve policy v1.1, OpenAPI and the six migrations.
- Compare monotone trees, CUDA TabResNet and Venn-ABERS against the frozen references. Both datasets selected 1D calibration. `HOLD_MODEL_PROMOTION` keeps v1.2.0 active. IEEE-CIS loss increased by USD 1,431.046 despite higher CP@100. See the [model card](docs/04-ml-reports/model-card.md) and [drift replay](docs/04-ml-reports/drift-report.md).
- Run three Uvicorn workers within a 72-connection budget and aggregate Prometheus metrics via tmpfs. Pin FastAPI 0.141.1 to keep OpenTelemetry outside the backend. Both sequential paths passed all 18 checks. At 50 clients the pool stayed below capacity and throughput fell to 63.011 RPS. See the [benchmark](docs/03-performance/latency-benchmark-report.md).
- Treat the new bundle as an evaluation candidate. Follow [ADR-006](docs/02-architecture/adr/ADR-006-v2-entity-graph-venn-abers-multiworker.md) for schema compatibility and rollback.

## v1.3.0 · PR-11 · WAVE_09 · Closed-loop MLOps

- Add queue pressure to REVIEW cost on the existing Redis read and projection calls. Persist the price and effective cost through Alembic `0006` and publish both in event metadata. OPEN falls back to the v1.1 base cost.
- Build as-of cohorts from scoring snapshots and delayed labels. Share mature positive weight with early confirmations according to the empirical delay CDF, preserving mature prevalence.
- Add a read-only paired shadow mSPRT with a time-uniform lower bound. `PROMOTE_READY` requires an independent admin decision. Keep the v1.2.0 model, frozen contracts and migrations `0001`–`0005`.
- Document the [feedback design](docs/02-architecture/learned-patterns.md) and [simulation results](docs/04-ml-reports/model-card.md). Release HTTP sequential p95 peaked at 17.699 ms. Backend and worker images measured 380,982,369 and 433,142,696 bytes.

## v1.2.1 · PR-10 · WAVE_08

- Reorganize the [README](README.md) around financial outcomes, the seven ML stages, validation-locked model selection, deployment and known limits. The metrics refer to v1.2.0.
- Set `alpha=1e-6` in the three sigmoid calibrators to preserve the previous regularization under scikit-learn 1.10. Load ONNX converters only during export so metadata checks avoid the legacy experimental imputer import in skl2onnx.
- Restrict pytest filters to the NumPy deprecation in the former drift library and the HTTPX warning in Starlette TestClient. All 129 tests passed with zero warnings. Contracts, serving code, artifacts and dependency lock remain unchanged.

## v1.2.0 · PR-09.1 · WAVE_07.5

- Deploy the Validation-ranked DualONNX 60/40 blend. IEEE-CIS simulated loss fell by USD 1,347.210 versus rc1. High-amount bias remains 0.795506. The GPU TabResNet and amount-conditioned maps remain research artifacts. ULB has no promotion.
- Combine both TreeSHAP vectors before ranking reasons. Run inference and explanation off the API loop. Use an isolated Redis loop, 25/50 ms timeouts, five failures and a five-second cooldown. The API pool defaults to 20 + 20.
- Enroll the new identity under a transaction advisory lock only for an untouched rc1 seed. Keep the old weights available for rollback and preserve operator changes on restart. No migration or contract changes.
- Close the local concurrent velocity hold. All 510 disk-backed events have projections and shadows. Sequential p95 passed all 18 runs. Concurrent p95 reached 316.420 ms at 25 clients. See [measurements](docs/03-performance/latency-benchmark-report.md).

## Earlier changes

- PR-09 introduces the v1.2 DualONNX bundle with a distinct model identity. Keep the previous bundle and register the new identity before switching an existing deployment. High-amount bias improved on IEEE-CIS while simulated loss increased by USD 518.938 versus rc1.
- Redis failures now return a degraded header and retain pending projections. The runtime adds review floors for missing velocity, small card bursts, rapid transactions and high-dollar cold starts. The frozen API body, decision costs and migrations are unchanged.
- Added disk-backed PostgreSQL concurrency measurements and a chronological replay of all 88,581 IEEE-CIS Holdout rows. The sequential 40 ms gate passes. Full-feature concurrency remains open because the final disk run degraded at 10 and 25. The bounded shadow queue now holds 512 entries and its completeness is checked.

- PR-08.1 closes the local 40 ms scoring gate for both Release HTTP and host ASGI. See [phase measurements](docs/03-performance/latency-benchmark-report.md). Use `--mode container` or `--mode asgi` with optional `--profile`.
- Scoring caches active model metadata with PostgreSQL revision checks, preloads Redis Lua and avoids per-checkout API pings. Retry transient 503 responses with the same idempotency key. TX2 marks the projection before scheduling the shadow write. Both transactions retain synchronous commit.

- PR-08 introduces amount-aware policy v1.1 and records primary and shadow audit data in the existing outbox. The feature schema, public scoring payload and migrations stay unchanged. Legacy thresholds are diagnostic.
- Stage 5 passes for the preassigned IEEE-CIS LightGBM. The ULB secondary loss trails Logistic. Production latency remains on hold. Rebuild both ONNX graphs and pack the selected isotonic and sigmoid calibrators together. See ADR-005 and the model card.

- PR-07.1 adds migration `0005_outbox_lease_and_sink_index`. Stop older relays before upgrading. Claim leases expire and publication confirmation is fenced. The latest event query uses a descending composite index.
- Build the separate streaming worker image and supply a strong `FRAUD_ADMIN_TOKEN` before rendering release Compose. Release startup rejects missing, short or placeholder tokens.
- Drift uses a checksummed float64 USD reference under `ml/artifacts/`. The ONNX sample file under `ml/data/processed/` stays float32. Use the standalone ASGI latency gate separately from the functional pytest suite.

- PR-07 adds an at-least-once Redpanda relay, an independent duplicate-safe sink and timestamped delayed labels. Run Alembic through `0004_stream_sink_and_drift` before scoring. Existing predictions have no scoring-time vector.
- Stream and drift workers use separate dependency groups. The former drift library at 0.7.23 requires pandas 2.x here. Score drift stays informational under HOLD.
- PostgreSQL and Redis now use internal service names only. Compose checks health for the database, cache, broker and backend. See the README for updated migration and startup commands.

- Apply migration `0003_outbox_publish` before starting PR-06.1. Existing outbox rows start unpublished, including rows already projected to Redis. Projection now uses a separate transaction without changing pooled connection isolation.
- Set `FRAUD_ADMIN_TOKEN` to require `X-Admin-Token` for model promotion and rollback. Unset preserves the previous behavior.
- Run `python -m ml.src.export_onnx` then `python -m ml.src.pack_serving` to refresh both models' validation thresholds. Seeding preserves existing model rows.
- Removed a redundant HTTP client dependency. CI now runs Ruff and mypy. Session guards cover Database factories and live tests fail when Docker is unavailable.

- Added the PR-06 ONNX scoring service, selective TreeSHAP, risk rules, review cases and isolated shadow inference. The frozen score DTO stays unchanged. Cases expose top_reasons.
- Migration 0002_scoring adds model thresholds, explanation storage and a transactional outbox for replay and Redis recovery. Apply migrations before startup. Set FRAUD_DATABASE_URL and FRAUD_REDIS_URL via the process environment.
- After WAVE_03 export, run `python -m ml.src.pack_serving` before the integration suite and backend image build. The local packed bundle in `ml/artifacts/runtime` contains both explainers. Only use trusted artifacts. Set MODEL_ARTIFACTS_DIR to select a bundle.
- Operational endpoints outside the frozen OpenAPI are GET /healthz, /readyz, /metrics and /v1/models plus POST /v1/models/{version}/promote and /v1/models/{version}/rollback. Rollback takes the replacement challenger version returned by promotion. Retired rows remain terminal.
- Keep model and rule mutation endpoints on a restricted network. Production promotion remains on hold pending independent financial validation.

- Added IEEE-CIS and ULB temporal audits, purged holdouts and a six-arm IEEE-CIS benchmark with MLflow tracking and paired confidence intervals.
- Added validation-only calibration, cost thresholds, tensor-only ONNX export for two families and selective TreeSHAP. Rebuild local artifacts before running the parity suite.
- Recorded financial and detection limitations in the model card and ablation study.

- Added DuckDB point-in-time features for DataFrames and Parquet and an atomic Redis Lua lookup with read-only probes and idempotent ingestion.
- Both stores expose the seven v1.0 model fields in contract order. WAVE_02 also returns the aliases `card_amt_sum_24h` and `device_unique_cards_24h`, plus seven-day mean, population z-score, and elapsed seconds. Select `FeatureSpec.model_columns` for model inputs.
- Added temporal leakage, cutoff, concurrent replay, and live Redis parity tests.

- Added the async PostgreSQL schema, partial unique indexes, Alembic migrations, and HTTP service foundation.
- Added the non-root backend image and commands for Compose, migrations, tests, and lint.
- Added feature contract validation and a DuckDB audit for local IEEE-CIS and ULB data.
