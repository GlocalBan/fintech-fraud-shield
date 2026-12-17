"""Sealed scoring is separate from replay-only comparisons and transfer training."""

import itertools
import sys
from dataclasses import asdict

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from ml.src import evaluate_policy_v1_1 as base
from ml.src.drift_monitor import chronological_windows
from ml.src.shadow_msprt import MSPRT
from ml.src.v3_apex.features_v3 import APEX_COLUMNS, WORK, sealed_pass
from ml.src.v3_apex.runtime_bundle import V3ApexInferenceBundle, encode, policy, prepare
from ml.src.v3_apex.select_v3 import outcomes, slices, verify_lock
from ml.src.v3_apex.train_v3_apex import BUNDLE, read, sha, write

CACHE = WORK / "sealed_scores.npz"
RESULT = WORK / "ieee.json"
HISTORY = base.DATA / "v22/replay.npz"


def daily_ci(t, savings):
    days = np.unique(t // 86400, return_inverse=True)[1]
    blocks = np.bincount(days, weights=savings)
    rng = np.random.default_rng(42)
    totals = blocks[rng.integers(len(blocks), size=(2000, len(blocks)))].sum(axis=1)
    return np.quantile(totals, [0.025, 0.975]).tolist()


def promotion(loss, verdict, wins, ap, parity, size, ms, diff):
    if (
        loss < 242039.768
        and verdict == "PROMOTE_READY"
        and wins >= 3
        and ap >= 0.201642
        and parity < 1e-5
        and size <= 8000000
        and ms <= 2.5
        and diff == 0
    ):
        return "RECOMMEND_V3_PROMOTION"
    return "HOLD_V3_RESEARCH"


def score():
    lock = verify_lock(WORK)
    if CACHE.exists() or RESULT.exists():
        raise FileExistsError("Score cache exists")
    bundle = V3ApexInferenceBundle(BUNDLE)
    events, mat, diff = sealed_pass()
    print("prefix parity", diff, flush=True)
    x = np.ascontiguousarray(mat[:, [APEX_COLUMNS.index(k) for k in lock["feature_order"]]])
    a = np.array([e.cents for e in events]) / 100
    t = np.array([e.ts for e in events])
    y = np.array([e.label for e in events])
    if len(y) != 88581:
        raise ValueError("Wrong cohort")
    p, act = bundle.predict(x, a)
    with CACHE.open("xb") as stream:
        np.savez(stream, x=x, y=y, a=a, t=t, p=p, act=act, diff=diff, lock=lock["validation_lock_sha256"])
    print(len(p), sha(CACHE), flush=True)


def shap_windows(x, windows, columns):
    # Exact path-dependent TreeSHAP on the primary TimeDecay branch, raw margins.
    model = lgb.Booster(model_str=(WORK / "primary.txt").read_text(encoding="utf-8"))
    cfg = read(BUNDLE / "bundle_config.json")
    if cfg["kinds"][cfg["primary"]] != "LGB":
        raise ValueError("Expected LightGBM primary")
    table = cfg["table"]
    mat = encode(x, table, prepare(table))
    names = [columns[1], columns[0], *columns[2:]]
    for name in columns[2:5]:
        names.extend((name + "_te", name + "_rel_log_freq"))
    values = []
    rng = np.random.default_rng(42)
    for w in windows:
        rows = mat[rng.choice(w, 5000, replace=False)]
        contrib = np.asarray(model.predict(rows, pred_contrib=True, num_threads=5))
        values.append(np.abs(contrib[:, :-1]).mean(axis=0))
    scores = np.average(np.array(values), axis=0, weights=[len(w) for w in windows])
    top = {names[i]: float(scores[i]) for i in np.argsort(-scores)[:8]}

    def similarity(a, b):
        return {
            "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
            "rho": float(spearmanr(a, b).statistic),
        }

    return {
        "names": names,
        "top": top,
        "values": np.array(values).tolist(),
        "vs_first": [similarity(values[0], v) for v in values],
        "vs_previous": [similarity(u, v) for u, v in itertools.pairwise(values)],
    }


def describe(y, p, a, cards):
    metrics = base.assess(y, p, a)
    return {
        "loss": metrics["loss"],
        "ap": float(average_precision_score(y, p)),
        "cp": base.precision_at(y, p, cards),
        "rates": metrics["rates"],
        "bias": metrics["slices"][-1]["bias"],
        "brier": metrics["brier"],
        "ece": metrics["ece"],
        "audit": slices(p, y, a),
    }


def compare():
    lock = verify_lock(WORK)
    if sha(HISTORY) != read(base.DATA / "v22/results.json")["replay_sha256"]:
        raise ValueError("Historical replay changed")
    with np.load(CACHE) as cache, np.load(HISTORY) as old:
        if str(cache["lock"]) != lock["validation_lock_sha256"]:
            raise ValueError("Wrong score cache")
        x, t, y, a, diff = (cache[k] for k in ("x", "t", "y", "a", "diff"))
        for key, arr in (("card", x[:, 2]), ("addr", x[:, 3]), ("label", y), ("amount", a), ("time", t)):
            np.testing.assert_array_equal(old[key], arr)
        points = {v: old[v] for v in ("v12", "v20", "v21", "v22")}
        points["v30"] = cache["p"]
        np.testing.assert_array_equal(cache["act"], base.evaluate_batch(points["v30"], a)[0])
    cards = np.array([f"card_{int(c)}_addr_{int(d) if d >= 0 else 'missing'}" for c, d in x[:, 2:4]])
    # Reuse the paired bootstrap with v1.2 as reference under the helper's reference key.
    ci = base.intervals(y, {**points, "Logistic": points["v12"]}, 1000)
    incumbent = points["v12"]
    costs = outcomes(incumbent, y, a)
    if abs(costs.sum() - 242039.768) > 1e-5:
        raise ValueError("Incumbent mismatch")
    prev = policy(incumbent, a)
    board = {}
    for k, p in points.items():
        trial = MSPRT()
        for old_act, new_act, label, usd in zip(prev, policy(p, a), y, a, strict=True):
            trial.update(str(old_act), str(new_act), int(label), float(usd))
        board[k] = {
            **describe(y, p, a, cards),
            **ci[k],
            "daily": daily_ci(t, costs - outcomes(p, y, a)),
            "msprt": asdict(trial.result()),
        }
        print(k, board[k]["loss"], board[k]["ap"], flush=True)
    windows = chronological_windows(t)
    breakdown = [
        {
            "n": len(w),
            "start": int(t[w[0]]),
            "end": int(t[w[-1]]),
            **{k: describe(y[w], points[k][w], a[w], cards[w]) for k in ("v12", "v30")},
        }
        for w in windows
    ]
    wins = sum(r["v30"]["loss"] < r["v12"]["loss"] for r in breakdown)
    candidate = board["v30"]
    proof = lock["final"]["proof"]
    verdict = promotion(
        candidate["loss"],
        candidate["msprt"]["verdict"],
        wins,
        candidate["ap"],
        proof["parity"],
        proof["bytes"],
        proof["p95_ms"],
        float(diff),
    )
    report = {
        "lock": lock["validation_lock_sha256"],
        "cache": sha(CACHE),
        "diff": float(diff),
        "models": board,
        "windows": breakdown,
        "wins": wins,
        "verdict": verdict,
        "days": len(np.unique(t // 86400)),
    }
    report["shap"] = shap_windows(x, windows, lock["feature_order"])
    write(RESULT, report)
    print(candidate["msprt"], wins, verdict, flush=True)


if __name__ == "__main__":
    {"score": score, "compare": compare}[sys.argv[1]]()
