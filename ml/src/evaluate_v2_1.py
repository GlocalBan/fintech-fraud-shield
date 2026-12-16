"""Train amount-weighted trees, seal unweighted calibration and evaluate IEEE-CIS once."""

import json
from dataclasses import asdict
from time import perf_counter_ns

import joblib  # type: ignore[import-untyped]
import numpy as np
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from backend.app.ml.portable import Curve, IntervalMap, SliceMap
from ml.src import evaluate_v2_0 as prior
from ml.src.evaluate_policy_v1_1 import DATA, ROLES
from ml.src.evaluate_v1_2 import digest
from ml.src.graph_data import ENCODERS, PREFIX
from ml.src.train_benchmark import fit_arm
from shared.decision_policy import evaluate_batch
from shared.feature_spec import SCHEMA_HASH

D = "ieee-cis"
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
BLENDS = (0.5, 0.6, 0.7, 0.8, 1.0)
DELTAS = (1.0, 0.1, 0.05, 0.025, 0.01, 0.005, 0.002, 0.001, 0.0)
WORK = DATA / "v21"
LOCK = WORK / "selection.json"
PROOF = WORK / "validation.json"
RECEIPT = WORK / "score.started"
RESULT = WORK / "results.json"
BUNDLE = prior.base.BUNDLE / "v21"


def graph(role):
    return WORK / f"{role}.onnx"


def amount_weights(amount, gamma, *, split):
    a = np.asarray(amount, dtype=float)
    if (
        split != "train"
        or gamma not in GAMMAS
        or a.ndim != 1
        or not a.size
        or not np.isfinite(a).all()
        or (a < 0).any()
    ):
        raise ValueError("Expected finite training amounts and a registered gamma")
    w = 1.0 + gamma * np.log1p(np.minimum(a, 5000.0))
    return w / w.mean()


def tree_path(gamma):
    return WORK / f"trees-{gamma:g}.joblib"


def train():

    WORK.mkdir(exist_ok=True)
    if LOCK.exists() or any(tree_path(g).exists() for g in GAMMAS):
        raise FileExistsError("Existing grid or sealed selection")
    x, y, a, _t, tr, val, early, late = prior.windows(D)
    print("Train/Validation/early/late", len(tr), len(val), len(early), len(late), flush=True)
    source = digest(PREFIX)
    for gamma in GAMMAS:
        w = amount_weights(a[tr], gamma, split="train")
        models = {role: fit_arm(arm, x, y, tr, cpu_only=True, sample_weight=w)[0] for arm, role in ROLES.items()}
        joblib.dump({"models": models, "gamma": gamma, "source": source}, tree_path(gamma))
        print("gamma", gamma, "weight mean", w.mean(), "range", w.min(), w.max(), flush=True)


def _curve(scores, y):
    # Bound segment slopes by 10 for float32 stability, then restore unweighted
    # prevalence by a single additive intercept with clipping at 0 and 1.
    fit = IsotonicRegression(out_of_bounds="clip").fit(scores, y)
    x = fit.X_thresholds_
    level = np.maximum.accumulate(np.clip(10 * x + np.minimum.accumulate(fit.y_thresholds_ - 10 * x), 0, 1))
    pred = np.interp(scores, x, level)
    low, high = -1.0, 1.0
    rate = y.mean()
    for _ in range(48):
        shift = (low + high) / 2
        if np.clip(pred + shift, 0, 1).mean() < rate:
            low = shift
        else:
            high = shift
    return Curve(x.tolist(), level.tolist(), (low + high) / 2)


def calibrate(scores, labels, amounts, *, split):
    raw, y, a = (np.asarray(v, dtype=float) for v in (scores, labels, amounts))
    if (
        split != "validation"
        or raw.ndim != 1
        or raw.shape != a.shape
        or y.shape != a.shape
        or not np.isfinite(a).all()
        or (a < 0).any()
        or not np.all((raw >= 0) & (raw <= 1))
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("Expected unweighted binary validation data")
    pooled = _curve(raw, y)
    high = a >= 500
    n = min(int(high.sum()), int((~high).sum()))
    if not n:
        return SliceMap(pooled, pooled, pooled, 0)
    # One common blend coefficient preserves the overall empirical mean.
    return SliceMap(pooled, _curve(raw[~high], y[~high]), _curve(raw[high], y[high]), n / (n + 500))


def read_trees(gamma):
    archive = joblib.load(tree_path(gamma))
    if archive["source"] != digest(PREFIX) or archive["gamma"] != gamma:
        raise ValueError("Training input drift")
    return archive["models"]


def candidates(raw, y, a, fit, check):
    targets, amounts = y[check], a[check]
    _, cost = evaluate_batch(targets, amounts)
    high = amounts >= 500
    guards = prior.base.GUARDS
    for weight in BLENDS:
        scores = weight * raw["champion"] + (1 - weight) * raw["challenger"]
        curve = calibrate(scores[fit], y[fit], a[fit], split="validation")
        va = prior.fit(scores[fit], y[fit], split="validation")
        lo, hi = va.bounds(scores[check])
        for method in ("unweighted_1d", "unweighted_2slice", "unweighted_venn_abers"):
            use_va = method == "unweighted_venn_abers"
            p = hi / (1 - lo + hi) if use_va else curve.predict(scores[check], amounts, method == "unweighted_2slice")
            trials = []
            for delta in DELTAS if use_va else (1.0,):
                actions = prior.decisions(p, amounts, hi - lo, delta)
                losses = np.where(
                    actions == "APPROVE", cost[:, 0], np.where(actions == "REVIEW", cost[:, 1], cost[:, 2])
                )
                review = float(np.mean(actions == "REVIEW"))
                block = float(np.mean(actions == "BLOCK"))
                trials.append(
                    {
                        "loss": float(losses.sum()),
                        "high_loss": float(losses[high].sum()),
                        "delta": delta,
                        "review": review,
                        "block": block,
                        "feasible": review <= guards["max_review_rate_holdout"]
                        and guards["min_block_rate_holdout"] <= block <= guards["max_block_rate_holdout"],
                    }
                )
            best = min(trials, key=lambda r: (not r["feasible"], r["loss"], -r["delta"]))
            yield dict(
                architecture="LightGBM" if weight == 1 else "DualONNX",
                weights=[weight, 1 - weight, 0.0],
                method=method,
                ap=float(average_precision_score(targets, p)),
                bias=float(p[high].sum() / targets[high].sum()),
                **best,
            )


def inputs(chosen):
    return {
        p.name: digest(p)
        for p in (
            PREFIX,
            ENCODERS,
            tree_path(chosen["gamma"]),
            prior.base.LOCK,
            DATA / "ceiling.lock.json",
            *(graph(k) for k in ROLES.values()),
        )
    }


def lock():
    if any(p.exists() for p in (LOCK, RECEIPT, RESULT)):
        raise FileExistsError("Selection sealed")
    x, y, a, t, tr, val, early, late = prior.windows(D)
    fit, check = np.searchsorted(val, early), np.searchsorted(val, late)
    grid = []
    for gamma in GAMMAS:
        models = read_trees(gamma)
        raw = {k: prior.native(v, x[val]) for k, v in models.items()}
        rows = [dict(gamma=gamma, **r) for r in candidates(raw, y[val], a[val], fit, check)]
        grid.extend(rows)
        print("validation", min(rows, key=prior.ranking), flush=True)
    chosen = min(grid, key=prior.ranking)
    if not chosen["feasible"]:
        raise ValueError("No feasible validation candidate")
    models = read_trees(chosen["gamma"])
    raw = {}
    for family, role in ROLES.items():
        prior.convert(models[role], family, graph(role), {"feature_order": prior.feature_order()})
        raw[role] = prior.native(models[role], x[val])
    scores = prior.mix(raw, chosen["weights"])
    curve = calibrate(scores, y[val], a[val], split="validation")
    va = prior.fit(scores, y[val], split="validation")
    predicted = curve.predict(scores, a[val], chosen["method"] == "unweighted_2slice")
    selection = {
        "schema_hash": SCHEMA_HASH,
        "policy": prior.base.fingerprint(),
        "grid": grid,
        "chosen": chosen,
        "promotion": "all seven checks and loss < 242039.768, mSPRT reported separately",
        "inputs": inputs(chosen),
        "graphs": {k: digest(graph(k)) for k in raw},
        "fit_end": int(t[early].max()),
        "check_start": int(t[late].min()),
        "check_end": int(t[late].max()),
        "test_start": prior.base.BOUNDS[D][-1],
        "training_n": len(tr),
        "validation_n": len(val),
        "background": np.median(x[tr], axis=0).tolist(),
        "ivap": va.dump(),
        "curve": asdict(curve),
        "prevalence": float(y[val].mean()),
        "curve_mean": float(predicted.mean()),
    }
    with LOCK.open("x", encoding="utf-8") as out:
        json.dump(selection, out, sort_keys=True, allow_nan=False)
    print("LOCKED", digest(LOCK), chosen, flush=True)


def verify(expected):
    if digest(LOCK) != expected:
        raise ValueError("Selection digest mismatch")
    m = json.loads(LOCK.read_text(encoding="utf-8"))
    if (
        m["schema_hash"] != SCHEMA_HASH
        or m["policy"] != prior.base.fingerprint()
        or m["inputs"] != inputs(m["chosen"])
        or min(m["grid"], key=prior.ranking) != m["chosen"]
    ):
        raise ValueError("Invalid selection evidence")
    return m


def validate(expected):
    from backend.app.ml.serving import Registry
    from ml.src.pack_serving import pack_v21

    m = verify(expected)
    proof = pack_v21(expected)
    reg = Registry(BUNDLE / "runtime")
    chosen = m["chosen"]
    x, _, _, _, _, val, _, _ = prior.windows(D)
    rows = x[val]
    raw = {}
    errors = {}
    for k, model in read_trees(chosen["gamma"]).items():
        raw[k] = prior.native(model, rows)
        out = reg.sessions[k].run(None, {"features": rows})[0][:, 1]
        errors[k] = float(abs(raw[k] - out).max())
    scores = prior.mix(raw, chosen["weights"])
    curve = SliceMap.load(m["curve"])
    va = IntervalMap.load(m["ivap"])
    sliced = chosen["method"] == "unweighted_2slice"
    if reg.use_va:
        lo, hi = va.bounds(scores)
        point = hi / (1 - lo + hi)
    else:
        point = curve.predict(scores, rows[:, 0], sliced)
    errors["calibrated"] = float(abs(reg.primary_scores(rows) - point).max())
    inference, calibration = [], []
    for i in range(1000):
        start = perf_counter_ns()
        reg.predict("champion", rows[i : i + 1])
        inference.append((perf_counter_ns() - start) / 1e6)
        start = perf_counter_ns()
        if reg.use_va:
            lower, upper = va.interval(float(scores[i]))
            result = upper / (1 - lower + upper)
        else:
            result = curve.scalar(float(scores[i]), float(rows[i, 0]), sliced)
        calibration.append((perf_counter_ns() - start) / 1e6)
        if abs(result - point[i]) > 1e-12:
            raise ValueError("Scalar parity")
    proof.update(
        lock=expected,
        rows=len(inference),
        validation_rows=len(val),
        errors=errors,
        max_abs_diff=max(errors.values()),
        inference_p95_ms=float(np.percentile(inference, 95)),
        calibration_p95_ms=float(np.percentile(calibration, 95)),
    )
    print(proof, flush=True)
    if proof["max_abs_diff"] >= 1e-5 or proof["inference_p95_ms"] >= 1 or proof["calibration_p95_ms"] >= 0.05:
        raise ValueError("Validation export gate")
    prior.base.save_json(PROOF, proof)


REPLAY = WORK / "replay.npz"


def score(expected):
    """Consume the previous release's immutable cohort once. Never call the training loader here."""
    from backend.app.ml.serving import Registry
    from ml.src.reference import load_reference, write_reference

    m = verify(expected)
    evidence = json.loads(PROOF.read_text(encoding="utf-8"))
    registry = Registry(BUNDLE / "runtime")
    if (
        evidence["lock"] != expected
        or registry.meta["release_v21"]["lock_sha256"] != expected
        or registry.ensemble["curve"] != m["curve"]
        or registry.ensemble["weights"] != m["chosen"]["weights"]
        or registry.ensemble["method"] != m["chosen"]["method"]
        or registry.delta != m["chosen"]["delta"]
        or registry.ensemble["ivap"] != m["ivap"]
        or any(digest(BUNDLE / "runtime" / (key + ".onnx")) != h for key, h in m["graphs"].items())
    ):
        raise ValueError("Validation evidence mismatch")
    if RESULT.exists() or REPLAY.exists():
        raise FileExistsError("Completed evaluation")
    with RECEIPT.open("x", encoding="utf-8") as out:
        out.write(expected)
    x = load_reference(prior.BUNDLE).astype(np.float32)
    with np.load(prior.WORK / f"{D}.paired.npz", allow_pickle=False) as pairs:
        t, a, y, old = (pairs[key] for key in ("ts", "amount", "label", "old"))
    with np.load(prior.REPLAY, allow_pickle=False) as cached:
        np.testing.assert_array_equal(t, cached["time"])
        v20 = cached["prob"]
    if (
        x.shape != (88581, 16)
        or len(t) != len(x)
        or t[0] != m["test_start"]
        or np.any(np.diff(t) < 0)
        or digest(prior.REPLAY) != json.loads(prior.RESULT.read_text(encoding="utf-8"))["replay_sha256"]
    ):
        raise ValueError("Misaligned cohort")
    np.testing.assert_array_equal(a.astype(np.float32), x[:, 0])
    core = np.ascontiguousarray(x[:, :12])
    policy, models = joblib.load(prior.base.LOCK)
    if policy != m["policy"]:
        raise ValueError("Frozen policy mismatch")
    logit = models[D]["Logistic"]
    rank = logit["model"].predict_proba(core)[:, 1]
    v12, _ = prior.previous(D, models[D], core)
    np.testing.assert_array_equal(evaluate_batch(v12, a)[0], old)
    p, lo, hi = registry.estimate(x)
    np.savez(
        REPLAY,
        time=t,
        prob=p,
        width=hi - lo,
        amount=a,
        label=y,
        v12=v12,
        v20=v20,
        rank=rank,
        logistic=logit["cal"].predict(rank),
        card=x[:, 2],
        addr=x[:, 3],
    )
    write_reference(BUNDLE, x)
    report(expected)


def report(expected):
    """Compute all metrics on the cached predictions, with no new model inference."""
    from ml.src.shadow_msprt import MSPRT

    meta = verify(expected)
    if RESULT.exists() or RECEIPT.read_text(encoding="utf-8") != expected:
        raise ValueError("Invalid evaluation receipt")
    proof = json.loads(PROOF.read_text(encoding="utf-8"))
    with np.load(REPLAY, allow_pickle=False) as replay:
        a, y = replay["amount"], replay["label"]
        cards = np.array(
            [
                f"card_{int(c)}_addr_{int(z) if z >= 0 else 'missing'}"
                for c, z in zip(replay["card"], replay["addr"], strict=True)
            ]
        )
        points = {
            "Always-Approve": np.zeros(len(y)),
            "Logistic": replay["logistic"],
            "v1.2": replay["v12"],
            "v2.0": replay["v20"],
            "v2.1": replay["prob"],
        }
        scores = {**points, "Logistic": replay["rank"]}
        actions = {name: evaluate_batch(point, a)[0] for name, point in points.items()}
        actions["v2.1"] = prior.decisions(points["v2.1"], a, replay["width"], meta["chosen"]["delta"])
    trial = MSPRT()
    for prev, new, label, usd in zip(actions["v1.2"], actions["v2.1"], y, a, strict=True):
        trial.update(str(prev), str(new), int(label), float(usd))
    intervals = prior.base.intervals(y, scores, 1000)
    results = {}
    for name, rank in scores.items():
        metrics = prior.base.assess(y, points[name], a, actions=actions[name])
        results[name] = {
            **metrics,
            **intervals[name],
            "ap": float(average_precision_score(y, rank)),
            "precision100": prior.base.precision_at(y, rank, cards),
            "bias": metrics["slices"][-1]["bias"],
        }
        print(name, results[name]["loss"], results[name]["bias"], flush=True)
    for ref, amount in (("v1.2", 242039.768), ("v2.0", 243470.814)):
        if abs(results[ref]["loss"] - amount) > 1e-6:
            raise ValueError("Frozen comparator drift")
    candidate = results["v2.1"]
    parity = proof["max_abs_diff"] < 1e-5 and proof["attribution_error"] < 1e-5 and proof["inference_p95_ms"] < 1
    checks = prior.base.promotion({**results, "LightGBM": candidate}, parity, prior.base.policy_parity())["checks"]
    checks["slices"] = all(row["ok"] for row in candidate["slices"])
    status = (
        "PROMOTED"
        if len(checks) == 7 and all(checks.values()) and candidate["loss"] < 242039.768
        else "HOLD_MODEL_PROMOTION"
    )
    prior.base.save_json(
        RESULT,
        {
            "models": results,
            "n": len(y),
            "checks": checks,
            "promotion_status": status,
            "msprt": asdict(trial.result()),
            "lock_sha256": expected,
            "replay_sha256": digest(REPLAY),
        },
    )
    for directory in (BUNDLE, BUNDLE / "runtime"):
        path = directory / "metadata.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["promotion_status"] = "PROMOTE_CHAMPION" if status == "PROMOTED" else status
        info["release_v21"]["checks"] = checks
        prior.base.save_json(path, info)
    print(status, checks, trial.result(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("train", "lock"):
        commands.add_parser(phase)
    for phase in ("validate", "score"):
        commands.add_parser(phase).add_argument("expected")
    args = parser.parse_args()
    if args.phase == "train":
        train()
    elif args.phase == "lock":
        lock()
    elif args.phase == "validate":
        validate(args.expected)
    else:
        score(args.expected)
