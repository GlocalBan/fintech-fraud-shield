"""Point-in-time history for accepted transactions, keyed by external_tx_id.

Inputs use tx_ts in UTC epoch seconds (microsecond precision), USD amount,
external_tx_id, card_uid and nullable device_id. Only FeatureSpec.model_columns
belong to the frozen model. The remaining columns support WAVE_02 analysis.
"""

import math
import tempfile
from numbers import Real
from pathlib import Path
from typing import SupportsInt

import duckdb
import pandas as pd

from shared.feature_spec import MICROS, SCHEMA_HASH, FeatureSpec, load_feature_spec


def build_card_uid(card1: object, addr1: object) -> str:
    def integer(value: object) -> int:
        if (
            not isinstance(value, Real)
            or not isinstance(value, SupportsInt)
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
            or value % 1
        ):
            raise ValueError("Expected a nonnegative integer for card1 or addr1")
        return int(value)

    address = "missing" if pd.isna(addr1) else str(integer(addr1))
    return f"card_{integer(card1)}_addr_{address}"


def _window_query(spec: FeatureSpec, columns: list[str]) -> str:
    # RANGE over integral microseconds excludes every peer at t, regardless of input order.
    hour, day, week = (seconds * MICROS for seconds in (spec.hour, spec.day, spec.week))
    email = "NULL::VARCHAR"
    if {"P_emaildomain", "addr1"} <= set(columns):
        email = """CASE WHEN length(trim(P_emaildomain::VARCHAR)) = strlen(trim(P_emaildomain::VARCHAR))
                    THEN lower(nullif(trim(P_emaildomain::VARCHAR), '')) || '|' || addr1::BIGINT::VARCHAR END"""
    return f"""
        WITH normalized AS (
            SELECT DISTINCT
                CASE WHEN regexp_full_match(external_tx_id::VARCHAR, '[A-Za-z0-9._-]{{1,128}}')
                     THEN external_tx_id::VARCHAR ELSE error('invalid external_tx_id') END AS tx_id,
                CASE WHEN regexp_full_match(card_uid::VARCHAR, '[A-Za-z0-9._-]{{1,128}}')
                     THEN card_uid::VARCHAR ELSE error('invalid card_uid') END AS card,
                CASE WHEN device_id IS NULL OR device_id::VARCHAR = '' THEN NULL
                     WHEN regexp_full_match(device_id::VARCHAR, '[A-Za-z0-9._-]{{1,128}}')
                     THEN device_id::VARCHAR ELSE error('invalid device_id') END AS device,
                {email} AS mail,
                CASE WHEN amount BETWEEN 0 AND 1000000 AND amount = try_cast(amount AS DECIMAL(9,2))
                     THEN (amount::DECIMAL(9,2) * 100)::BIGINT ELSE error('invalid USD amount') END AS cents,
                CASE WHEN tx_ts BETWEEN 0 AND 9007199254 AND tx_ts = try_cast(tx_ts AS DECIMAL(22,6))
                     THEN (tx_ts::DECIMAL(22,6) * {MICROS})::BIGINT ELSE error('invalid tx_ts') END AS ts
            FROM events
        ), accepted AS (
            SELECT * FROM normalized
            QUALIFY CASE WHEN count(*) OVER (PARTITION BY tx_id) = 1 THEN true
                         ELSE error('conflicting external_tx_id') END
        ), history AS (
            SELECT *,
                count(*) OVER card_hour AS card_tx_count_1h,
                count(*) OVER card_day AS card_tx_count_24h,
                coalesce(sum(cents) OVER card_hour, 0) / 100 AS card_amount_sum_1h,
                coalesce(sum(cents) OVER card_day, 0) / 100 AS card_amount_sum_24h,
                count(device) OVER device_hour AS device_tx_count_1h,
                count(device) OVER device_day AS device_tx_count_24h,
                count(DISTINCT card) FILTER (WHERE device IS NOT NULL) OVER device_day AS device_distinct_cards_24h,
                count(DISTINCT device) OVER card_week AS distinct_devices_per_card_7d,
                count(DISTINCT card) FILTER (WHERE mail IS NOT NULL) OVER email_day AS distinct_cards_per_email_24h,
                count(DISTINCT card) FILTER (WHERE device IS NOT NULL) OVER device_hour AS distinct_cards_per_device_1h,
                count(DISTINCT mail) OVER card_week AS distinct_email_keys_per_card_7d,
                count(*) OVER card_week AS n,
                sum(cents) OVER card_week AS total,
                sum(cents * cents) OVER card_week AS squares,
                max(ts) OVER card_week AS last_ts
            FROM accepted
            WINDOW
                card_hour AS (PARTITION BY card ORDER BY ts RANGE BETWEEN {hour} PRECEDING AND 1 PRECEDING),
                card_day AS (PARTITION BY card ORDER BY ts RANGE BETWEEN {day} PRECEDING AND 1 PRECEDING),
                card_week AS (PARTITION BY card ORDER BY ts RANGE BETWEEN {week} PRECEDING AND 1 PRECEDING),
                device_hour AS (PARTITION BY device ORDER BY ts RANGE BETWEEN {hour} PRECEDING AND 1 PRECEDING),
                email_day AS (PARTITION BY mail ORDER BY ts RANGE BETWEEN {day} PRECEDING AND 1 PRECEDING),
                device_day AS (PARTITION BY device ORDER BY ts RANGE BETWEEN {day} PRECEDING AND 1 PRECEDING)
        ), stats AS (
            -- n * stddev_pop(cents) via exact HUGEINT moments avoids cancellation near the amount limit.
            SELECT *, sqrt(n * squares - total * total) AS scaled_std FROM history
        )
        SELECT tx_id AS external_tx_id, card_tx_count_1h, card_tx_count_24h,
               card_amount_sum_1h, card_amount_sum_24h,
               device_tx_count_1h, device_tx_count_24h, device_distinct_cards_24h,
               distinct_devices_per_card_7d, distinct_cards_per_email_24h, distinct_cards_per_device_1h,
               distinct_email_keys_per_card_7d,
               card_amount_sum_24h AS card_amt_sum_24h,
               CASE WHEN n = 0 THEN 0.0 ELSE total / n / 100 END AS card_amt_mean_7d,
               CASE WHEN n < 2 OR scaled_std <= {spec.std_floor} * 100 * n THEN 0.0
                    ELSE (cents::HUGEINT * n - total) / scaled_std END AS card_amt_zscore_7d,
               coalesce((ts - last_ts) / {MICROS}, -1.0) AS time_since_last_tx_sec,
               device_distinct_cards_24h AS device_unique_cards_24h
        FROM stats ORDER BY ts, tx_id
    """


def compute_features(transactions: pd.DataFrame, *, schema_hash: str = SCHEMA_HASH) -> pd.DataFrame:
    """Return one row per distinct accepted transaction, ordered by event time and ID."""
    spec = load_feature_spec(schema_hash)
    with duckdb.connect(config={"threads": 2}) as db:
        db.register("events", transactions)
        return db.sql(_window_query(spec, list(transactions.columns))).df()


def compute_parquet(source: Path, target: Path, *, schema_hash: str = SCHEMA_HASH) -> None:
    """Run the same query directly between Parquet files with a bounded DuckDB buffer pool."""
    spec = load_feature_spec(schema_hash)
    if source.resolve() == target.resolve():
        raise ValueError("Use separate input and output Parquet files")
    with (
        tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as spill,
        duckdb.connect(config={"threads": 2, "memory_limit": "1GB", "temp_directory": spill}) as db,
        tempfile.TemporaryDirectory(dir=target.parent) as stage,
    ):
        db.execute("SET preserve_insertion_order = false")
        db.read_parquet(str(source)).create_view("events")
        output = Path(stage) / "features.parquet"
        db.sql(_window_query(spec, db.table("events").columns)).write_parquet(str(output))
        output.replace(target)
