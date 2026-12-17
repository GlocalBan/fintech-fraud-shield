"""Compare private TX1 snapshots to an independent, event-time DuckDB replay."""

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from ml.src.offline_feature_store import compute_features
from shared.feature_spec import ROOT, SCHEMA_HASH, load_feature_spec

TOLERANCE = 1e-6
# This query is for a complete, bounded replay DB. Raw identity stays in PostgreSQL.
SNAPSHOT_QUERY = """
SELECT jsonb_build_object('external_tx_id',t.external_tx_id,'device_id',t.device_id,
    'features',t.features,'amount',t.amount,'card_uid',t.card_uid,'tx_timestamp',t.tx_timestamp,
    '_chronon_snapshot',o.payload->'_chronon_snapshot')
FROM transactions t JOIN scoring_outbox o ON t.id=o.transaction_id
ORDER BY t.tx_timestamp,t.external_tx_id
"""


def release_metadata():
    path = ROOT / "ml/artifacts/v22/runtime/metadata.json"
    manifest = json.loads((ROOT / "backend/app/ml/release.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["bundles"]["v22"]["metadata.json"]:
        raise ValueError("Untrusted encoder metadata")
    return json.loads(path.read_text(encoding="utf-8"))


def compare_snapshots(records, metadata=None):
    """Require full history, including shared device and email events, from a cold start."""
    meta = release_metadata() if metadata is None else metadata
    spec = load_feature_spec(meta["schema_hash"])
    order = spec.contract["x-model-feature-order"]
    if not records or meta["feature_order"] != order:
        raise ValueError("Missing replay or incompatible encoder order")
    raw = []
    online = []
    core = []
    for row in records:
        snap = row.get("_chronon_snapshot")
        if not snap or snap.get("schema_hash") != SCHEMA_HASH:
            raise ValueError("Missing snapshot or schema mismatch")
        stamp = datetime.fromisoformat(row["tx_timestamp"])
        features = row["features"]
        if (
            stamp.tzinfo is None
            or datetime.fromisoformat(snap["tx_ts"]) != stamp
            or snap["card_uid"] != row["card_uid"]
            or snap["amount"] != row["amount"]
            or features["TransactionAmt"] != row["amount"]
        ):
            raise ValueError("Snapshot identity mismatch")
        delta = stamp - datetime(1970, 1, 1, tzinfo=UTC)
        seconds = Decimal(delta.days * 86400 + delta.seconds) + Decimal(delta.microseconds) / 1000000
        raw.append(
            {
                **features,
                "external_tx_id": row["external_tx_id"],
                "card_uid": row["card_uid"],
                "device_id": row.get("device_id"),
                "tx_ts": seconds,
                "amount": row["amount"],
            }
        )
        values = []
        for name in order[:5]:
            value = features.get(name)
            if name in meta["category_maps"]:
                value = meta["category_maps"][name].get(value, meta["imputation_defaults"][name])
            elif value is None:
                value = meta["imputation_defaults"][name]
            values.append(value)
        core.append(values)
        online.append(snap["features_16"])
    events = pd.DataFrame(raw)
    if events["external_tx_id"].duplicated().any():
        raise ValueError("Duplicate transaction identity")
    replay = compute_features(events).set_index("external_tx_id")
    velocity = replay.loc[events["external_tx_id"].tolist(), order[5:]].to_numpy()
    # Match the model input precision on the offline side only. Preserve any injected online skew.
    expected = np.column_stack((core, velocity)).astype(np.float32)
    actual = np.asarray(online, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Invalid snapshot vector")
    diff = np.abs(expected - actual)
    columns = {
        name: {
            "max_abs_diff": float(col.max()),
            "mean_abs_diff": float(col.mean()),
            "skew_breached": bool(col.max() >= TOLERANCE),
        }
        for name, col in zip(order, diff.T, strict=True)
    }
    return {
        "status": "CHRONON_PARITY_PASS" if diff.max() < TOLERANCE else "CHRONON_SKEW_DETECTED",
        "rows": len(raw),
        "max_abs_diff": float(diff.max()),
        "columns": columns,
    }
