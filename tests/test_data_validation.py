from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from ml.src.data_validation import validate_features
from ml.src.eda_temporal_audit import audit_dataset

SCHEMA_HASH = "0c1e2c5e9cd8a7caaf26f028f2bf419019f3debbd9c3c4f86b87273d243ea140"


@pytest.fixture
def vector():
    return pd.DataFrame(
        [
            {
                "TransactionAmt": 12.50,
                "ProductCD": "W",
                "card1": 2001,
                "addr1": None,
                "P_emaildomain": "example.test",
                "card_tx_count_1h": 0,
                "card_tx_count_24h": 0,
                "card_amount_sum_1h": 0.0,
                "card_amount_sum_24h": 0.0,
                "device_tx_count_1h": 0,
                "device_tx_count_24h": 0,
                "device_distinct_cards_24h": 0,
                "distinct_devices_per_card_7d": 0,
                "distinct_cards_per_email_24h": 0,
                "distinct_cards_per_device_1h": 0,
                "distinct_email_keys_per_card_7d": 0,
            }
        ]
    )


def test_valid_vector_and_nullable_integer(vector):
    vector["addr1"] = [123.0]
    pd.testing.assert_frame_equal(validate_features(vector, schema_hash=SCHEMA_HASH), vector)
    vector["addr1"] = [None]
    pd.testing.assert_frame_equal(validate_features(vector, schema_hash=SCHEMA_HASH), vector)


def test_missing_required_column(vector):
    with pytest.raises(SchemaErrors):
        validate_features(vector.drop(columns="card_tx_count_1h"), schema_hash=SCHEMA_HASH)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("TransactionAmt", -0.01),
        ("TransactionAmt", float("nan")),
        ("TransactionAmt", float("inf")),
        ("TransactionAmt", "12.50"),
        ("ProductCD", "INVALID"),
        ("card_tx_count_1h", 0.5),
        ("card1", True),
        ("P_emaildomain", ""),
    ],
)
def test_invalid_features(vector, column, value):
    vector[column] = [value]
    with pytest.raises(SchemaErrors):
        validate_features(vector, schema_hash=SCHEMA_HASH)


def test_extra_and_reordered_columns(vector):
    with pytest.raises(SchemaErrors):
        validate_features(vector.assign(uncontracted_7d=0), schema_hash=SCHEMA_HASH)
    with pytest.raises(SchemaErrors):
        validate_features(vector[vector.columns[::-1]], schema_hash=SCHEMA_HASH)


def test_hash_mismatch(vector):
    with pytest.raises(ValueError, match="schema_hash"):
        validate_features(vector, schema_hash="0" * 64)


def test_temporal_audit_uses_elapsed_week_boundaries(tmp_path: Path):
    path = tmp_path / "creditcard.csv"
    path.write_text("Time,Class,Amount\n10,0,5\n12,1,6\n604809,0,7\n604810,1,8\n", encoding="utf-8")
    report = audit_dataset(path, "ulb")
    assert report["transactions"] == 4
    assert report["fraud"] == 2
    assert report["fraud_rate"] == 0.5
    assert [(week["week"], week["transactions"], week["fraud"]) for week in report["weeks"]] == [(0, 3, 1), (1, 1, 1)]


def test_temporal_audit_rejects_nonbinary_labels(tmp_path: Path):
    path = tmp_path / "train_transaction.csv"
    path.write_text("TransactionDT,isFraud\n123,1\n124,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="binary"):
        audit_dataset(path, "ieee-cis")
