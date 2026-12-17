"""Compare the five nested/crossed packs, strictly on the development prefix."""

import gc
import json

import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ml.src.v3_apex.features_v3 import APEX_COLUMNS, PACKS, TABLE, WORK, apex, development
from ml.src.v3_apex.prune_v3 import evaluate, folds, load

RESULT = WORK / "shootout.json"
EXTRA = WORK / "fx.npy"


def data():
    t, y, a, x, m = load()
    return t, y, a, np.column_stack([x[:, :18], np.load(EXTRA)[: len(t)]]), m


def choose(board):
    best = 15
    for n in (17, 18, 21, 24):
        left, right = board[str(best)], board[str(n)]
        if (
            left["risk"] - right["risk"] >= 500
            and sum(x < y for x, y in zip(right["losses"], left["losses"], strict=True)) >= 4
        ):
            best = n
    return best


def main():
    events = development()
    gate = pq.read_table(TABLE, columns=["transaction_id", "tx_ts", "label", "amount_cents"])
    for name, attr in zip(gate.column_names, ("tx_id", "ts", "label", "cents"), strict=True):
        np.testing.assert_array_equal(gate[name].to_numpy(), [getattr(e, attr) for e in events])
    np.save(EXTRA, apex(events))
    del events
    gc.collect()
    d = data()
    splits = list(folds(d[0]))
    board = {}
    for n, cols in PACKS.items():
        row = evaluate(cols, d, splits, None, universe=APEX_COLUMNS)
        board[str(n)] = {k: row[k] for k in ("losses", "risk", "gain_sum", "folds")}
        print(n, row["losses"], row["risk"], flush=True)
        gc.collect()
    a = json.loads((WORK / "gate_a_pruning.json").read_text(encoding="utf-8"))
    assert board["18"]["losses"] == a["leaderboard"]["G0+G1"]["losses"]
    best = choose(board)
    RESULT.write_text(json.dumps({"board": board, "best": best}, indent=2), encoding="utf-8")
    print("F_star", best)


if __name__ == "__main__":
    main()
