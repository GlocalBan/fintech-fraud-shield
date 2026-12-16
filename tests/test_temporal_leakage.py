import math

import duckdb
import pandas as pd
import pytest

from ml.src.offline_feature_store import build_card_uid, compute_features, compute_parquet

T = 1_800_000_000
MODEL = (
    "card_tx_count_1h",
    "card_tx_count_24h",
    "card_amount_sum_1h",
    "card_amount_sum_24h",
    "device_tx_count_1h",
    "device_tx_count_24h",
    "device_distinct_cards_24h",
    "distinct_devices_per_card_7d",
    "distinct_cards_per_email_24h",
    "distinct_cards_per_device_1h",
    "distinct_email_keys_per_card_7d",
)
EXTRA = (
    "card_amt_sum_24h",
    "card_amt_mean_7d",
    "card_amt_zscore_7d",
    "time_since_last_tx_sec",
    "device_unique_cards_24h",
)


def event(tx, offset, amount, card="card_1", device="phone"):
    return {"external_tx_id": tx, "tx_ts": T + offset, "amount": amount, "card_uid": card, "device_id": device}


def features(events):
    rows = compute_features(pd.DataFrame(events)).set_index("external_tx_id")
    assert tuple(rows.columns) == MODEL + EXTRA
    return rows


def test_card_uid_normalization():
    assert build_card_uid(2001.0, 110.0) == "card_2001_addr_110"
    assert build_card_uid(2001, None) == "card_2001_addr_missing"
    assert build_card_uid(2001, float("nan")) == "card_2001_addr_missing"
    for invalid in (None, -1, 1.5, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            build_card_uid(invalid, 110)


def test_half_open_cutoffs_and_population_std():
    rows = features(
        [
            event("expired", -604801, 500),
            event("week", -604800, 10),
            event("old", -86401, 20),
            event("day", -86400, 30),
            event("outside", -3601, 40),
            event("hour", -3600, 50),
            event("inside", -3599, 60),
            event("shared", -1, 12, "card_2"),
            event("target", 0, 70),
        ]
    )
    assert rows.loc["target"].to_dict() == pytest.approx(
        {
            "card_tx_count_1h": 2,
            "card_tx_count_24h": 4,
            "card_amount_sum_1h": 110,
            "card_amount_sum_24h": 180,
            "device_tx_count_1h": 3,
            "device_tx_count_24h": 5,
            "device_distinct_cards_24h": 2,
            "distinct_devices_per_card_7d": 1,
            "distinct_cards_per_email_24h": 0,
            "distinct_cards_per_device_1h": 2,
            "distinct_email_keys_per_card_7d": 0,
            "card_amt_sum_24h": 180,
            "card_amt_mean_7d": 35,
            "card_amt_zscore_7d": 35 / math.sqrt(1750 / 6),
            "time_since_last_tx_sec": 3599,
            "device_unique_cards_24h": 2,
        },
        abs=1e-10,
        rel=0,
    )


def test_cold_start_missing_device_and_zero_variance():
    rows = features(
        [
            event("first", 0, 0.10, device=None),
            event("next", 1, 0.10, device=""),
            event("equal", 2, 1.50, device=None),
            event("cold_again", 604803, 30, device=""),
        ]
    )
    for tx in ("first", "cold_again"):
        assert rows.loc[tx].to_dict() == {
            field: -1 if field == "time_since_last_tx_sec" else 0 for field in MODEL + EXTRA
        }
    assert rows.loc["next", "card_amt_zscore_7d"] == rows.loc["equal", "card_amt_zscore_7d"] == 0
    assert rows.loc["equal", "card_amount_sum_1h"] == 0.20
    assert not rows.filter(regex="^device_").to_numpy().any()


def test_mutating_future_and_adding_simultaneous_sibling_cannot_change_target():
    history = [event("a", -100, 20), event("b", -1, 40), event("target", 0, 70)]
    future = [event("f1", 1, 0.25), event("f2", 3600, 1.75)]
    before = features(history + future)
    mutated = [dict(row, amount=999999, card_uid="other", device_id="other") for row in future]
    after = features((history + mutated + [event("sibling", 0, 850000)])[::-1])
    assert before.loc["target", "card_amt_zscore_7d"] == 4
    assert (before.loc["target"] - after.loc["target"]).abs().max() == 0.0


def test_duplicate_external_ids_and_subsecond_history():
    original = event("one", 0, 0.01)
    rows = features([original, original, event("two", 0.000001, 0.02)])
    assert rows.index.is_unique
    assert rows.loc["two", "card_tx_count_1h"] == 1
    assert rows.loc["two", "time_since_last_tx_sec"] == 0.000001
    with pytest.raises(duckdb.InvalidInputException, match="conflicting"):
        features([original, dict(original, amount=1)])


@pytest.mark.parametrize("bad", [{"amount": -1}, {"amount": 0.005}, {"amount": float("nan")}, {"card_uid": ""}])
def test_invalid_transaction_rejected(bad):
    with pytest.raises(duckdb.InvalidInputException):
        features([{**event("invalid", 0, 1), **bad}])


def test_hash_gate_fails_before_computation():
    with pytest.raises(ValueError, match="schema_hash"):
        compute_features(pd.DataFrame([event("tx", 1, 1)]), schema_hash="0" * 64)


def test_parquet_to_parquet_without_pandas_materialization(tmp_path, monkeypatch):
    source, target = tmp_path / "events.parquet", tmp_path / "features.parquet"
    with duckdb.connect() as db:
        db.sql("""
            SELECT 'tx-' || i AS external_tx_id, 1700000000 + i AS tx_ts,
                   'card-' || i % 100 AS card_uid, 'phone-' || i % 200 AS device_id,
                   19.99::DECIMAL(9, 2) AS amount
            FROM range(50000) t(i)
        """).write_parquet(str(source))
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pytest.fail("eager pandas input"))
    compute_parquet(source, target)
    with duckdb.connect() as db:
        assert db.execute("SELECT count(*) FROM read_parquet(?)", [str(target)]).fetchone() == (50000,)
        last = db.execute(
            "SELECT card_tx_count_1h, card_tx_count_24h, card_amt_sum_24h FROM read_parquet(?) "
            "WHERE external_tx_id = 'tx-49999'",
            [str(target)],
        ).fetchone()
        assert last == (36, 499, 9975.01)
