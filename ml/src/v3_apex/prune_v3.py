"""Gate A only. Run python -m ml.src.v3_apex.prune_v3 after features_v3.

Five expanding folds extend the v2.2 cuts backwards by two Check windows.
Each Cal is a validation set for early stopping and Platt, never a Check.
Report paired group ablations, then add only individual winners in group order.
"""

import hashlib
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from ml.src.v3_apex.features_v3 import COLUMNS, CONFIG, GAP, GROUPS, PRIOR, START, STOP, TABLE, WORK, N
from shared.decision_policy import evaluate_batch

OUTPUT = WORK / "gate_a_pruning.json"
PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.08,
    "num_leaves": 31,
    "seed": CONFIG["seed"],
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 4,
    "verbosity": -1,
}
ROUNDS, PATIENCE = 160, 20


def folds(t):
    if not len(t) or np.any(np.diff(t) < 0) or t[-1] > STOP or t[-1] + GAP >= START:
        raise ValueError("Expected ordered development data with terminal embargo")
    cuts = np.searchsorted(t, t[len(t) * np.arange(52, 100, 8) // 100]).tolist() + [len(t)]
    for lo, mid, end in zip(cuts[:-2], cuts[1:-1], cuts[2:], strict=True):
        tr = np.arange(np.searchsorted(t, t[lo] - GAP))
        cal = np.arange(lo, np.searchsorted(t, t[mid] - GAP))
        check = np.arange(mid, end)
        if not min(len(tr), len(cal), len(check)):
            raise ValueError("Insufficient history between embargoes")
        yield tr, cal, check


def recode(ids, mapping, train_end):
    # First-seen IDs in the file are storage keys, never a global model vocabulary.
    seen = set(np.unique(ids[:train_end]))
    codes = np.full(len(mapping) + 1, -1, dtype=np.float32)
    ordered = sorted(key for key, idx in mapping.items() if idx in seen)
    for i, key in enumerate(ordered):
        codes[mapping[key]] = i
    return codes[ids.astype(np.int32)]


def realized(p, labels, usd):
    actions = evaluate_batch(p, usd)[0]
    costs = evaluate_batch(labels, usd)[1]
    choice = np.select([actions == "BLOCK", actions == "REVIEW"], [2, 1], default=0)
    return float(np.choose(choice, costs.T).sum())


def risk(loss):
    return float(np.mean(loss) + 0.5 * np.std(loss))


def summary(loss, baseline):
    if len(loss) != 5 or not np.isfinite(loss).all():
        raise ValueError("Expected five finite losses")
    score = risk(loss)
    if baseline is None:
        delta, wins, verdict = 0.0, 0, "BASE"
    else:
        delta = score - risk(baseline)
        wins = int(np.sum(np.asarray(loss) < np.asarray(baseline)))
        verdict = "KEEP" if delta <= -1000 and wins >= 4 else "DROP"
    return {
        "losses": loss,
        "mean": float(np.mean(loss)),
        "std": float(np.std(loss)),
        "risk": score,
        "delta_vs_g0": delta,
        "wins": wins,
        "verdict": verdict,
    }


def load():
    file = pq.ParquetFile(TABLE)
    meta = json.loads(file.schema_arrow.metadata[b"gate_a"])
    if (
        file.metadata.num_rows != N
        or meta["start"] != START
        or meta["prior"] != PRIOR
        or meta["groups"] != {k: list(v) for k, v in GROUPS.items()}
    ):
        raise ValueError("Wrong research pack")
    t = file.read(columns=["tx_ts"])["tx_ts"].to_numpy()
    if t[-1] >= START or np.any(np.diff(t) < 0):
        raise ValueError("Out of bounds")
    end = int(np.searchsorted(t, STOP, side="right"))
    if t[end - 1] != STOP:
        raise ValueError("Unexpected cutoff")
    data = file.read().slice(0, end)
    x = np.column_stack([data[k].to_numpy() for k in COLUMNS])
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected finite float32 features")
    return t[:end], data["label"].to_numpy(), data["amount_cents"].to_numpy() / 100.0, x, meta["categories"]


def evaluate(names, data, splits, baseline, *, universe=COLUMNS):
    _, y, usd, x, mapping = data
    columns = [c for group in names for c in GROUPS[group]] if universe == COLUMNS else list(names)
    matrix = x[:, [universe.index(c) for c in columns]].copy(order="C")
    gain = np.zeros(len(columns))
    losses, stats = [], []
    for tr, cal, check in splits:
        for name, codes in mapping.items():
            j = columns.index(name)
            matrix[: check[-1] + 1, j] = recode(x[: check[-1] + 1, universe.index(name)], codes, len(tr))
        train = lgb.Dataset(matrix[tr], label=y[tr], feature_name=columns)
        valid = lgb.Dataset(matrix[cal], label=y[cal], reference=train)
        model = lgb.train(
            PARAMS, train, ROUNDS, valid_sets=[valid], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)]
        )
        # The binary objective's raw margin is the log-odds, before the sigmoid.
        logit_cal = model.predict(matrix[cal], raw_score=True, num_threads=4)
        platt = LogisticRegression(alpha=1.0, solver="lbfgs", tol=1e-10, max_iter=500)
        platt.fit(np.asarray(logit_cal)[:, None], y[cal])
        logit_check = model.predict(matrix[check], raw_score=True, num_threads=4)
        p = platt.predict_proba(np.asarray(logit_check)[:, None])[:, 1]
        losses.append(realized(p, y[check], usd[check]))
        gain += model.feature_importance(importance_type="gain", iteration=model.best_iteration)
        stats.append(
            {
                "best_iteration": model.best_iteration,
                "platt_intercept": float(platt.intercept_[0]),
                "platt_slope": float(platt.coef_[0, 0]),
                "pr_auc": float(average_precision_score(y[check], p)),
            }
        )
    result = summary(losses, baseline)
    result.update(
        columns=columns,
        ncols=len(columns),
        folds=stats,
        gain_sum={columns[i]: float(gain[i]) for i in np.argsort(-gain, kind="stable")},
    )
    return result


def describe(data, windows):
    t, y, _, x, _ = data
    check = windows[2]
    high = x[check, -2:] != np.float32(PRIOR)

    def describe_window(ids):
        return {"n": len(ids), "start": int(t[ids[0]]), "end": int(t[ids[-1]]), "positives": int(y[ids].sum())}

    return {
        **{key: describe_window(idx) for key, idx in zip(("train", "cal", "check"), windows, strict=True)},
        "non_prior_coverage_pct": {
            "addr1": float(high[:, 0].mean() * 100),
            "card1": float(high[:, 1].mean() * 100),
            "either": float(high.any(axis=1).mean() * 100),
            "both": float(high.all(axis=1).mean() * 100),
        },
    }


def main():
    start = perf_counter()
    data = load()
    splits = list(folds(data[0]))
    board: dict[str, dict] = {}

    def run(groups):
        key = "+".join(groups)
        baseline = board["G0"]["losses"] if board else None
        entry = board[key] = evaluate(groups, data, splits, baseline)
        print(key, entry["losses"], entry["risk"], entry["wins"], entry["verdict"], flush=True)
        return entry["verdict"]

    run(["G0"])
    winners = [g for g in list(GROUPS)[1:] if run(["G0", g]) == "KEEP"]
    for size in range(2, len(winners) + 1):
        run(["G0", *winners[:size]])
    eligible = [k for k, v in board.items() if v["verdict"] != "DROP"]
    best = min(eligible, key=lambda k: (board[k]["risk"], board[k]["ncols"]))
    result = {
        "gate": "A",
        "dataset": "ieee-cis",
        "holdout_start": START,
        "prefix_rows": N,
        "embargo_seconds": GAP,
        "table_sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest(),
        "params": PARAMS,
        "max_rounds": ROUNDS,
        "patience": PATIENCE,
        "policy": "1.1",
        "platt_alpha": 1.0,
        "prior": PRIOR,
        "prior_strength": 10,
        "folds": [describe(data, w) for w in splits],
        "leaderboard": board,
        "individual_winners": winners,
        "f_star": best,
        "top10_gain": dict(list(board[best]["gain_sum"].items())[:10]),
        "decision": "UNLOCK_GATE_B" if best != "G0" else "STOP_AT_V2_2_1",
        "elapsed_s": perf_counter() - start,
    }
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUTPUT)
    print(result["decision"], best, result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
