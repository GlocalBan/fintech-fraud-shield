"""Stage 5. Run 'lock' first, then 'score' once. Only score opens test partitions."""

import argparse
import hashlib
import json

import duckdb
import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss  # type: ignore[import-untyped]

from ml.src.calibrate_and_policy import Calibration, calibrate, cost, optimize, reliability
from ml.src.train_benchmark import CONFIG, DATA, ML, RAW, SEED, encode, fit_arm
from shared.decision_policy import SPEC, evaluate_batch, evaluate_decision

# Fixed chronological WAVE_03 boundaries (row offset before test, train end, validation bounds, test start).
BOUNDS = {
    "ieee-cis": (501959, 10178800, 10438003, 12892631, 13151880),
    "ulb": (242083, 129328, 132929, 147727, 151328),
}
ARMS = ("Logistic", "LightGBM", "XGBoost")
ROLES = {"LightGBM": "champion", "XGBoost": "challenger"}
LOCK = DATA / "policy_v11.lock.joblib"
REPORT = DATA / "policy_v11.json"
BUNDLE = ML / "artifacts"
GUARDS = SPEC["guardrails"]


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def partition(dataset, *, holdout):
    """Read disjoint row ranges. Never call the training loader that materializes all labels."""
    offset, end, start, stop, test = BOUNDS[dataset]
    if dataset == "ieee-cis":
        with duckdb.connect(config={"threads": 1}) as db:
            source = db.read_parquet(str(DATA / "ieee_cis_features.parquet"))
            frame = (source.limit(1000000000, offset) if holdout else source.limit(offset)).df()
        ts = frame.tx_ts.to_numpy(dtype=int)
        y = frame.label.to_numpy(dtype=int)
        amounts = frame.TransactionAmt.to_numpy(dtype=float)
    else:
        path = RAW / "ulb/creditcard.csv"
        frame = pd.read_csv(
            path,
            encoding="utf-8",
            skiprows=range(1, offset + 1) if holdout else None,
            nrows=None if holdout else offset,
        ).sort_values("Time", kind="stable")
        ts = frame.Time.to_numpy(dtype=int)
        y = frame.Class.to_numpy(dtype=int)
        amounts = frame.Amount.to_numpy(dtype=float)
    gap = CONFIG["embargo_sec"][dataset]
    if (
        np.any(np.diff(ts) < 0)
        or not np.isin(y, [0, 1]).all()
        or end + gap > start
        or stop + gap > test
        or (ts.min() != test if holdout else ts.max() >= test or len(ts) != offset)
    ):
        raise ValueError("Unexpected chronological boundary")
    train = np.flatnonzero(ts <= end)
    val = np.flatnonzero((ts >= start) & (ts <= stop))
    cards = None
    if dataset == "ieee-cis":
        if holdout:
            # Same identifier as train_benchmark.build_dataset. No raw card number is persisted.
            cards = (
                "card_"
                + frame.card1.astype(str)
                + "_addr_"
                + frame.addr1.astype("Int64").astype("string").fillna("missing")
            ).to_numpy()
            mapping = json.loads((BUNDLE / "metadata.json").read_text(encoding="utf-8"))["category_maps"]
            for col, lookup in mapping.items():
                frame[col] = frame[col].map(lookup)
            x = frame[CONFIG["MODEL_FEATURE_ORDER"]].fillna(-1).to_numpy(dtype=np.float32)
        else:
            x, mapping = encode(frame, train)
            if mapping != json.loads((BUNDLE / "metadata.json").read_text(encoding="utf-8"))["category_maps"]:
                raise ValueError("Encoder drift")
    else:
        x = frame.drop(columns=["Class", "Time"]).to_numpy(dtype=np.float32)
    return x, y, amounts, ts, train, val, cards


def assess(y, p, a, *, actions=None):
    if actions is None:
        actions, _ = evaluate_batch(p, a)
    # Realized label-conditional costs, not self-reported expected risk.
    _, outcomes = evaluate_batch(y, a)
    losses = np.choose(np.select([actions == "BLOCK", actions == "REVIEW"], [2, 1], default=0), outcomes.T)
    slices = []
    for mask in (a < 25, (a >= 25) & (a < 100), (a >= 100) & (a < 500), a >= 500):
        n = int(mask.sum())
        rate = float(y[mask].mean()) if n else None
        mean = float(p[mask].mean()) if n else None
        bias = float(p[mask].sum() / y[mask].sum()) if rate else None
        ok = (
            bias is not None
            and GUARDS["min_slice_calibration_bias_ratio"] <= bias <= GUARDS["max_slice_calibration_bias_ratio"]
        )
        slices.append({"n": n, "fraud": rate, "mean": mean, "bias": bias, "loss": float(losses[mask].sum()), "ok": ok})
    rates = [float(np.mean(actions == key)) for key in SPEC["actions"]]
    ok = (
        GUARDS["min_block_rate_holdout"] <= rates[2] <= GUARDS["max_block_rate_holdout"]
        and rates[1] <= GUARDS["max_review_rate_holdout"]
    )
    brier, ece = reliability(y, p)
    return {
        "loss": float(losses.sum()),
        "brier": brier,
        "ece": ece,
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "rates": rates,
        "action_ok": ok,
        "slices": slices,
    }


def candidates(raw, y):
    from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

    return {
        "raw": Calibration("raw", None),
        "sigmoid": Calibration("sigmoid", LogisticRegression(alpha=1e-6, max_iter=500).fit(raw[:, None], y)),
        "isotonic": Calibration("isotonic", IsotonicRegression(out_of_bounds="clip").fit(raw, y)),
    }


def select_calibration(raw, y, amount, ts, gap, *, split):
    if split != "validation" or np.any(np.diff(ts) < 0) or gap <= 0:
        raise ValueError("Ordered Validation only")
    boundary = ts[len(ts) // 2]
    fit, check = ts < boundary - gap, ts >= boundary
    if any(len(np.unique(y[mask])) != 2 for mask in (fit, check)):
        raise ValueError("Need both classes in both validation subwindows")
    metrics = {
        name: assess(y[check], cal.predict(raw[check]), amount[check])
        for name, cal in candidates(raw[fit], y[fit]).items()
    }

    def rank(name):
        m = metrics[name]
        return m["loss"], m["brier"], m["logloss"], m["ece"], sum(not s["ok"] for s in m["slices"])

    choice = min(metrics, key=rank)
    # Refit the chosen family on all validation observations before freezing.
    return candidates(raw, y)[choice], {
        "choice": choice,
        "fit_end": int(ts[fit].max()),
        "select_start": int(boundary),
        "fit_n": int(fit.sum()),
        "select_n": int(check.sum()),
        "candidates": metrics,
    }


def fingerprint():
    return hashlib.sha256(json.dumps(SPEC, sort_keys=True).encode("utf-8")).hexdigest()


def lock():
    if LOCK.exists() or REPORT.exists():
        raise FileExistsError("Existing v1.1 selection or score. Preserve the original experiment.")
    locked = {}
    for dataset in BOUNDS:
        x, y, a, ts, train, val, _ = partition(dataset, holdout=False)
        print(dataset, "Train/Val", len(train), len(val), int(y[train].sum()), int(y[val].sum()), flush=True)
        arms = {}
        for arm in ARMS:
            if dataset == "ieee-cis" and arm in ROLES:
                model, _ = joblib.load(DATA / f"{arm}.joblib")
            else:
                model, *_ = fit_arm(arm, x[train], y[train], np.arange(len(train)), cpu_only=True)
            p = model.predict_proba(x[val])[:, 1].astype(float)
            cal, metrics = select_calibration(
                p, y[val], a[val], ts[val], CONFIG["embargo_sec"][dataset], split="validation"
            )
            legacy, _ = calibrate(p, y[val], split="validation")
            thresholds = optimize(y[val], legacy.predict(p), a[val])
            arms[arm] = {"model": model, "cal": cal, "validation": metrics, "legacy": legacy, "thresholds": thresholds}
            print(arm, metrics["choice"], flush=True)
        locked[dataset] = arms
    joblib.dump((fingerprint(), locked), LOCK)
    save_json(
        DATA / "policy_v11.validation.json",
        {k: {arm: s["validation"] for arm, s in v.items()} for k, v in locked.items()},
    )
    print("LOCKED", hashlib.sha256(LOCK.read_bytes()).hexdigest(), flush=True)


def precision_at(y, score, cards):
    if cards is not None:
        _, idx = np.unique(cards, return_inverse=True)
        risk, truth = np.zeros(idx.max() + 1), np.zeros(idx.max() + 1)
        np.maximum.at(risk, idx, score)
        np.maximum.at(truth, idx, y)
        score, y = risk, truth
    if len(y) < 100:
        raise ValueError("At least 100 entities required")
    return float(y[np.argsort(-score, kind="stable")[:100]].mean())


def intervals(y, scores, n):
    """Paired row bootstrap with score ties grouped, including the constant baseline."""
    rng = np.random.default_rng(SEED)
    groups = {}
    for arm, p in scores.items():
        order = np.argsort(-p)
        groups[arm] = (order, np.flatnonzero(np.r_[np.diff(p[order]) != 0, True]))
    samples = np.empty((len(scores), n))
    for i in range(n):
        w = np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y))
        positives = w * y
        for j, (order, ends) in enumerate(groups.values()):
            total = np.cumsum(w[order])[ends]
            tp = np.cumsum(positives[order])[ends]
            samples[j, i] = np.sum(np.diff(tp, prepend=0) * tp / np.maximum(total, 1)) / max(tp[-1], 1)

    def ci(v):
        return np.quantile(v, [0.025, 0.975]).tolist()

    base = samples[list(scores).index("Logistic")]
    return {arm: {"ci": ci(s), "delta": ci(s - base)} for arm, s in zip(scores, samples, strict=True)}


def promotion(models, onnx_ok, policy_ok):
    c = models["LightGBM"]
    checks = {
        "pr_auc": c["delta"][0] > 0,
        "vs_logistic": c["loss"] < models["Logistic"]["loss"],
        "vs_approve": c["loss"] < models["Always-Approve"]["loss"],
        "actions": c["action_ok"] and c["rates"][2] > 0,
        "onnx": onnx_ok,
        "policy": policy_ok,
    }
    return {"checks": checks, "status": "PROMOTE_CHAMPION" if all(checks.values()) else "HOLD_MODEL_PROMOTION"}


def policy_parity():
    rng = np.random.default_rng(SEED)
    p, a = rng.random(1000), rng.uniform(0, 5000, 1000)
    actions, losses = evaluate_batch(p, a)
    for i, (prob, usd) in enumerate(zip(p, a, strict=True)):
        d = evaluate_decision(float(prob), float(usd))
        if d.action != actions[i] or max(abs(losses[i] - list(d.expected_losses.values()))) > 1e-12:
            return False
    return True


def onnx_error(path, x, raw, cal):
    import onnxruntime as ort  # type: ignore[import-untyped]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    pred = session.run(["probabilities"], {"features": x[:1000]})[0][:, 1].astype(float)
    if pred.shape != (1000,) or not np.isfinite(pred).all():
        raise ValueError("Invalid ONNX tensor")
    return {
        "raw": float(abs(raw[:1000] - pred).max()),
        "calibrated": float(abs(cal.predict(raw[:1000]) - cal.predict(pred)).max()),
    }


def evaluate_holdout(dataset, arms, stage, errors):
    from ml.src.reference import load_reference

    x, y, a, _, _, _, cards = partition(dataset, holdout=True)
    if dataset == "ieee-cis":
        np.testing.assert_array_equal(load_reference(BUNDLE), x)
    print("Evaluating", dataset, len(y), int(y.sum()), flush=True)
    raw = {"Always-Approve": np.zeros(len(y))}
    models = {}
    for name in ("Always-Approve", *ARMS):
        if name == "Always-Approve":
            prob = raw[name]
            original = float(y @ a)
        else:
            entry = arms[name]
            p = entry["model"].predict_proba(x)[:, 1].astype(float)
            raw[name] = p
            prob = entry["cal"].predict(p)
            original = float(cost(y, entry["legacy"].predict(p), a, *entry["thresholds"]).sum())
            if dataset == "ieee-cis" and name in ROLES:
                errors[name] = onnx_error(stage / f"{ROLES[name]}.onnx", x, p, entry["cal"])
        metrics = assess(y, prob, a)
        metrics.update(
            ap=float(average_precision_score(y, raw[name])),
            legacy_loss=original,
            precision100=precision_at(y, raw[name], cards),
        )
        models[name] = metrics
    for name, ci in intervals(y, raw, CONFIG["bootstrap_resamples"]).items():
        m = models[name]
        m.update(ci)
        m["delta_usd"] = {baseline: m["loss"] - models[baseline]["loss"] for baseline in ("Always-Approve", "Logistic")}
    return {"n": len(y), "fraud": int(y.sum()), "models": models}


def score(expected_digest):
    import tempfile
    from pathlib import Path

    from ml.src.export_onnx import export_locked

    if REPORT.exists() or hashlib.sha256(LOCK.read_bytes()).hexdigest() != expected_digest:
        raise ValueError("Already scored or selection digest mismatch")
    policy_hash, locked = joblib.load(LOCK)
    if policy_hash != fingerprint() or locked.keys() != BOUNDS.keys():
        raise ValueError("Incomplete or incompatible selection")
    meta = json.loads((BUNDLE / "metadata.json").read_text(encoding="utf-8"))
    errors: dict[str, dict[str, float]] = {}
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        export_locked(locked["ieee-cis"], stage, meta)
        results = {d: evaluate_holdout(d, arms, stage, errors) for d, arms in locked.items()}
        parity = policy_parity()
        onnx_ok = len(errors) == 2 and all(max(v.values()) < 1e-5 for v in errors.values())
        gate = promotion(results["ieee-cis"]["models"], onnx_ok, parity)
        summary = {
            "policy_version": SPEC["policy_version"],
            "policy_sha256": policy_hash,
            "selection_sha256": expected_digest,
            "promotion_status": gate["status"],
            "non_gating_while_hold": gate["status"] == "HOLD_MODEL_PROMOTION",
            "gate": gate["checks"],
            "onnx_errors": errors,
        }
        save_json(
            REPORT,
            dict(
                **summary,
                holdout=results,
                validation={d: {arm: e["validation"] for arm, e in arms.items()} for d, arms in locked.items()},
            ),
        )
        print(summary, flush=True)
        if not onnx_ok or not parity:
            raise ValueError("Parity gate failed. Retain the previous bundle.")
        meta.update(summary)
        meta["legacy_v1_0_test_metrics"] = meta["test_metrics"]
        meta["test_metrics"] = {role: results["ieee-cis"]["models"][arm] for arm, role in ROLES.items()}
        meta["calibrators"] = {role: locked["ieee-cis"][arm]["cal"].name for arm, role in ROLES.items()}
        save_json(stage / "metadata.json", meta)
        for path in stage.iterdir():
            path.replace(BUNDLE / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    commands.add_parser("lock")
    commands.add_parser("score").add_argument("digest")
    args = parser.parse_args()
    if args.phase == "lock":
        lock()
    else:
        score(args.digest)
