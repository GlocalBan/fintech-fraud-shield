"""Materialize only the chronological IEEE-CIS prefix before the v2 lock."""

import csv
import hashlib
import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ml.src import evaluate_policy_v1_1 as base
from ml.src.offline_feature_store import compute_parquet
from ml.src.train_benchmark import CONFIG, DATA, RAW, encode, feature_order
from shared.feature_spec import SCHEMA_HASH

WORK = DATA / "v20"
PREFIX = WORK / "development.parquet"
ENCODERS = WORK / "encoders.json"


def materialize(target: Path, *, development: bool):
    # The raw transactions are chronological. Avoid reading the future partition
    # into either the window query or an encoder before selection is sealed.
    n, _, _, _, test = base.BOUNDS["ieee-cis"]
    root = RAW / "ieee-cis"
    frame = pd.read_csv(
        root / "train_transaction.csv",
        encoding="utf-8",
        nrows=n if development else None,
        usecols=[
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "ProductCD",
            "card1",
            "addr1",
            "P_emaildomain",
            "isFraud",
        ],
        dtype={"TransactionAmt": str},
    )
    if development and (len(frame) != n or frame.TransactionDT.max() >= test):
        raise ValueError("Unexpected development prefix")
    devices = {}
    last = int(frame.TransactionID.max())
    with (root / "train_identity.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            uid = int(row["TransactionID"])
            if uid > last:
                break
            if row["DeviceInfo"]:
                devices[uid] = hashlib.sha256(row["DeviceInfo"].encode("utf-8")).hexdigest()
    frame["device_id"] = frame.TransactionID.map(devices)
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as folder, duckdb.connect(config={"threads": 2}) as db:
        source, hist = Path(folder) / "source.parquet", Path(folder) / "hist.parquet"
        db.register("raw_events", frame)
        db.sql("""SELECT TransactionID::VARCHAR AS external_tx_id, TransactionDT AS tx_ts, isFraud AS label,
              TransactionAmt::DECIMAL(12,4)::DECIMAL(9,2) AS amount, ProductCD, card1, addr1::BIGINT AS addr1, P_emaildomain,
              'card_' || card1 || '_addr_' || coalesce(addr1::BIGINT::VARCHAR,'missing') AS card_uid, device_id
              FROM raw_events""").write_parquet(str(source))
        compute_parquet(source, hist)
        db.read_parquet(str(source)).create_view("source")
        db.read_parquet(str(hist)).create_view("hist")
        fields = ", ".join(feature_order()[1:])
        db.sql(f"""SELECT tx_ts, label, amount AS TransactionAmt, {fields}
          FROM source JOIN hist USING(external_tx_id) ORDER BY tx_ts, external_tx_id""").write_parquet(str(target))


def development(dataset):
    if dataset == "ulb":
        return base.partition(dataset, holdout=False)
    _, end, start, stop, test = base.BOUNDS[dataset]
    with duckdb.connect() as db:
        frame = db.read_parquet(str(PREFIX)).df()
    t = frame.tx_ts.to_numpy(dtype=int)
    if t.max() >= test or np.any(np.diff(t) < 0) or end + CONFIG["embargo_sec"][dataset] > start:
        raise ValueError("Training chronology violation")
    train = np.flatnonzero(t <= end)
    val = np.flatnonzero((t >= start) & (t <= stop))
    x, mapping = encode(frame, train)
    if mapping != json.loads(ENCODERS.read_text(encoding="utf-8")):
        raise ValueError("Training category drift")
    return x, frame.label.to_numpy(dtype=int), frame.TransactionAmt.to_numpy(dtype=float), t, train, val, None


def prepare():
    WORK.mkdir(exist_ok=True)
    if (WORK / "selection.json").exists():
        raise FileExistsError("Selection sealed")
    materialize(PREFIX, development=True)
    with duckdb.connect() as db:
        frame = db.read_parquet(str(PREFIX)).df()
    _, mapping = encode(frame, np.flatnonzero(frame.tx_ts.to_numpy() <= base.BOUNDS["ieee-cis"][1]))
    base.save_json(ENCODERS, mapping)
    for dataset in base.BOUNDS:
        x, y, a, t, train, val, _ = development(dataset)
        early = val[t[val] < t[val[len(val) // 2]] - CONFIG["embargo_sec"][dataset]]
        if max(t[train]) + CONFIG["embargo_sec"][dataset] > min(t[early]):
            raise ValueError("Embargo violation")
        idx = np.r_[train, early]
        np.savez(
            WORK / f"{dataset}.gpu.npz",
            x=x[idx],
            y=y[idx],
            amount=a[idx],
            ts=t[idx],
            n=len(train),
            schema_hash=SCHEMA_HASH,
            columns=feature_order(),
            seed=CONFIG["seed"],
        )
        print(dataset, x.shape, len(train), len(val), int(y[train].sum()), int(y[val].sum()), t.max(), flush=True)


if __name__ == "__main__":
    prepare()
