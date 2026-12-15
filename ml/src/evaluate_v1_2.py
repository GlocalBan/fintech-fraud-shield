"""Separate validation-only lock and one-shot, locked evaluation for release v1.2."""

import hashlib

import joblib  # type: ignore[import-untyped]
import numpy as np
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from ml.src import evaluate_policy_v1_1 as base
from ml.src.calibrate_and_policy import Calibration
from shared.decision_policy import evaluate_batch

LOCK = base.DATA / "policy_v12.lock.joblib"
RESULT = base.DATA / "policy_v12.json"
VALIDATION = base.DATA / "policy_v12.validation.json"
ARMS = ("LightGBM", "XGBoost")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrations(raw, y, amount, *, split):
    if split != "validation" or len(np.unique(y)) != 2 or not np.all(np.isfinite(amount) & (amount >= 0)):
        raise ValueError("Require validation observations from both classes")
    result = {}
    for name, weights in (("unweighted", None), ("log1p", np.log1p(amount)), ("sqrt", np.sqrt(amount))):
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y, sample_weight=weights)
        sig = LogisticRegression(C=1e6, max_iter=500).fit(raw[:, None], y, sample_weight=weights)
        result["isotonic/" + name] = Calibration("isotonic", iso)
        result["sigmoid/" + name] = Calibration("sigmoid", sig)
    return result


def choose(rows, baseline):
    feasible = [r for r in rows if abs(r["bias"] - 1) < abs(baseline - 1)]
    if not feasible:
        raise ValueError("No candidate satisfies the high-amount constraint")
    return min(feasible, key=lambda r: (r["loss"], abs(r["bias"] - 1)))


def eligible(checks, loss, bias, candidate_loss, candidate_bias):
    return all(checks.values()) and (candidate_loss < loss or abs(candidate_bias - 1) < abs(bias - 1))


def search(dataset, entries):
    x, y, a, t, _, val, _ = base.partition(dataset, holdout=False)
    x, y, a, t = x[val], y[val], a[val], t[val]
    boundary = t[len(t) // 2]
    fit = t < boundary - base.CONFIG["embargo_sec"][dataset]
    check = t >= boundary
    if t[fit].max() + base.CONFIG["embargo_sec"][dataset] > t[check].min():
        raise ValueError("Embargo violation")
    raw = {arm: entries[arm]["model"].predict_proba(x)[:, 1].astype(float) for arm in ARMS}
    predictions = {}
    for arm in ARMS:
        scores = raw[arm]
        cals = calibrations(scores[fit], y[fit], a[fit], split="validation")
        predictions[arm] = {name: cal.predict(scores[check]) for name, cal in cals.items()}
    # Reproduce the rc1 family on early validation only. Its saved calibrator
    # already saw late validation labels and cannot serve as a selection reference.
    family = entries["LightGBM"]["cal"].name
    baseline = predictions["LightGBM"][family + "/unweighted"] if family != "raw" else raw["LightGBM"][check]
    target, amount = y[check], a[check]
    high = amount >= 500
    if not target[high].sum():
        raise ValueError("Missing high-amount positives")
    reference = base.assess(target, baseline, amount)
    _, costs = evaluate_batch(target, amount)
    grid = []
    for lgb, p in predictions["LightGBM"].items():
        for xgb, q in predictions["XGBoost"].items():
            for step in range(11):
                w = step / 10
                blend = w * p + (1 - w) * q
                actions, _ = evaluate_batch(blend, amount)
                loss = np.where(
                    actions == "APPROVE", costs[:, 0], np.where(actions == "REVIEW", costs[:, 1], costs[:, 2])
                )
                grid.append(
                    {
                        "lgbm": lgb,
                        "xgb": xgb,
                        "w": w,
                        "bias": float(blend[high].sum() / target[high].sum()),
                        "loss": float(loss.sum()),
                    }
                )
    choice = choose(grid, reference["slices"][-1]["bias"])
    selected = {}
    for arm, key in zip(ARMS, ("lgbm", "xgb"), strict=True):
        selected[base.ROLES[arm]] = calibrations(raw[arm], y, a, split="validation")[choice[key]]
    return selected, {
        "choice": choice,
        "reference": reference,
        "fit_end": int(t[fit].max()),
        "check_start": int(boundary),
        "fit_n": int(fit.sum()),
        "check_n": int(check.sum()),
        "grid": grid,
    }


def lock():
    if any(p.exists() for p in (LOCK, VALIDATION, RESULT)):
        raise FileExistsError("Do not replace locked results")
    policy, entries = joblib.load(base.LOCK)
    if policy != base.fingerprint():
        raise ValueError("Policy mismatch")
    selection = {}
    validation = {}
    for dataset in base.BOUNDS:
        maps, report = search(dataset, entries[dataset])
        validation[dataset] = report
        selection[dataset] = {"maps": maps, "choice": report["choice"], "check_start": report["check_start"]}
        print(dataset, report["choice"], "reference", report["reference"]["slices"][-1]["bias"], flush=True)
    base.save_json(VALIDATION, validation)
    joblib.dump((digest(base.LOCK), digest(VALIDATION), selection), LOCK)
    print("LOCKED", digest(LOCK), flush=True)


def check_onnx(x, expected, selection):
    from time import perf_counter_ns

    from backend.app.ml.serving import Registry
    from ml.src.pack_serving import portable_calibration

    registry = Registry(base.BUNDLE / "runtime")
    maps = {role: portable_calibration(cal) for role, cal in selection["maps"].items()}
    weight = selection["choice"]["w"]
    actual = registry.blend(x, weight, maps)
    error = float(np.max(abs(actual - expected)))
    durations = []
    for row in x[:1000]:
        start = perf_counter_ns()
        registry.blend(row[None, :], weight, maps)
        durations.append((perf_counter_ns() - start) / 1e6)
    return {"max_abs_diff": error, "p50_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95))}


def evaluate(dataset, entries, selection):
    from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

    from ml.src.reference import load_reference

    x, y, amount, t, _, _, cards = base.partition(dataset, holdout=True)
    if dataset == "ieee-cis":
        np.testing.assert_array_equal(x, load_reference(base.BUNDLE))
    raw = {arm: entries[arm]["model"].predict_proba(x)[:, 1].astype(float) for arm in base.ARMS}
    weight = selection["choice"]["w"]
    lgb, xgb = (selection["maps"][base.ROLES[arm]].predict(raw[arm]) for arm in ARMS)
    blend = weight * lgb + (1 - weight) * xgb
    rc = entries["LightGBM"]["cal"].predict(raw["LightGBM"])
    scores = {"Logistic": raw["Logistic"], "rc1": raw["LightGBM"], "blend": blend}
    intervals = base.intervals(y, scores, base.CONFIG["bootstrap_resamples"])
    models = {}
    for name, p in (("rc1", rc), ("blend", blend), ("Logistic", entries["Logistic"]["cal"].predict(raw["Logistic"]))):
        result = base.assess(y, p, amount)
        result.update(
            intervals[name],
            ap=float(average_precision_score(y, scores[name])),
            precision100=base.precision_at(y, scores[name], cards),
        )
        models[name] = result
    record = {"n": len(y), "positives": int(y.sum()), "models": models, "always_approve": float(y @ amount)}
    if dataset == "ieee-cis":
        parity = check_onnx(x, blend, selection)
        old, new = models["rc1"], models["blend"]
        gate = base.promotion(
            {"LightGBM": new, "Logistic": models["Logistic"], "Always-Approve": {"loss": record["always_approve"]}},
            parity["max_abs_diff"] < 1e-5,
            base.policy_parity(),
        )
        checks = gate["checks"]
        checks["onnx_latency"] = parity["p95_ms"] < 0.5
        checks["slices"] = all(s["ok"] for s in new["slices"])
        accepted = eligible(checks, old["loss"], old["slices"][-1]["bias"], new["loss"], new["slices"][-1]["bias"])
        record.update(checks=checks, parity=parity, activate_blend=accepted)
        np.savez(base.DATA / "replay_v12.npz", time=t, prob=blend if accepted else rc)
    return record


def score(expected_digest):
    if RESULT.exists() or digest(LOCK) != expected_digest:
        raise ValueError("Mismatched selection or completed experiment")
    prior, validation, selection = joblib.load(LOCK)
    if digest(base.LOCK) != prior or digest(VALIDATION) != validation:
        raise ValueError("Changed validation or model bundle")
    policy, entries = joblib.load(base.LOCK)
    if base.fingerprint() != policy:
        raise ValueError("Unexpected decision policy")
    results = {}
    for dataset in base.BOUNDS:
        results[dataset] = evaluate(dataset, entries[dataset], selection[dataset])
        print(dataset, results[dataset]["n"], flush=True)
    base.save_json(
        RESULT,
        {"lock_sha256": expected_digest, "holdout": results, "replay_sha256": digest(base.DATA / "replay_v12.npz")},
    )
    primary = results["ieee-cis"]
    print(primary["checks"], primary["parity"], "activate_blend", primary["activate_blend"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    commands.add_parser("lock")
    commands.add_parser("score").add_argument("digest")
    args = parser.parse_args()
    if args.phase == "lock":
        lock()
    else:
        score(args.digest)
