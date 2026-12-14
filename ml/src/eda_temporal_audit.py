"""Report observed elapsed-week fraud rates from local IEEE-CIS and ULB CSVs."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import duckdb

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "ieee-cis": ("ieee-cis/train_transaction.csv", "TransactionDT", "isFraud"),
    "ulb": ("ulb/creditcard.csv", "Time", "Class"),
}
WEEK_SECONDS = 7 * 24 * 60 * 60


class Week(TypedDict):
    week: int
    transactions: int
    fraud: int
    fraud_rate: float


class Report(TypedDict):
    transactions: int
    fraud: int
    fraud_rate: float
    min_event_seconds: float
    max_event_seconds: float
    weeks: list[Week]


def audit_dataset(path: Path, dataset: str) -> Report:
    _, event, label = INPUTS[dataset]
    with duckdb.connect() as db:
        db.execute("SET threads = 2")
        db.execute("SET memory_limit = '512MB'")
        rows = db.execute(
            f'''
            WITH source AS (
                SELECT try_cast("{event}" AS DOUBLE) AS event_seconds,
                       try_cast("{label}" AS DOUBLE) AS fraud
                FROM read_csv(?, encoding = 'utf-8')
            ),
            bucketed AS (
                SELECT *, floor((event_seconds - min(event_seconds) OVER ()) / ?) AS week,
                       event_seconds IS NULL OR NOT isfinite(event_seconds) OR event_seconds < 0
                       OR fraud IS NULL OR fraud NOT IN (0, 1) AS invalid
                FROM source
            )
            SELECT week, count(*), count(*) FILTER (WHERE fraud = 1),
                   count(*) FILTER (WHERE invalid), min(event_seconds), max(event_seconds)
            FROM bucketed GROUP BY week ORDER BY week
            ''',
            [str(path), WEEK_SECONDS],
        ).fetchall()

    if not rows or any(row[3] for row in rows):
        raise ValueError(f"{dataset} requires data with nonnegative finite event seconds and binary fraud labels")
    weeks: list[Week] = [
        {"week": int(week), "transactions": count, "fraud": fraud, "fraud_rate": fraud / count}
        for week, count, fraud, *_ in rows
    ]
    transactions = sum(week["transactions"] for week in weeks)
    fraud = sum(week["fraud"] for week in weeks)
    return {
        "transactions": transactions,
        "fraud": fraud,
        "fraud_rate": fraud / transactions,
        "min_event_seconds": rows[0][4],
        "max_event_seconds": rows[-1][5],
        "weeks": weeks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "ml/data/raw")
    args = parser.parse_args()
    results = {}
    for dataset, (filename, _, _) in INPUTS.items():
        path = args.raw_dir / filename
        results[dataset] = (
            audit_dataset(path, dataset)
            if path.is_file()
            else {
                "status": "NOT_VERIFIED",
                "reason": f"missing {filename}",
            }
        )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

