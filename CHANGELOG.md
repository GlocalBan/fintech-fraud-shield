# Changelog

## [Unreleased]

- Added DuckDB point-in-time features for DataFrames and Parquet and an atomic Redis Lua lookup with read-only probes and idempotent ingestion.
- Both stores expose the seven v1.0 model fields in contract order. WAVE_02 also returns the aliases `card_amt_sum_24h` and `device_unique_cards_24h`, plus seven-day mean, population z-score, and elapsed seconds. Select `FeatureSpec.model_columns` for model inputs.
- Added temporal leakage, cutoff, concurrent replay, and live Redis parity tests.

- Added the async PostgreSQL schema, partial unique indexes, Alembic migrations, and HTTP service foundation.
- Added the non-root backend image and commands for Compose, migrations, tests, and lint.
- Added feature contract validation and a DuckDB audit for local IEEE-CIS and ULB data. Real dataset statistics remain unverified.
