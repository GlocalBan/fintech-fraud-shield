"""WAVE_12. Rolling selection never opens holdout data. Score consumes a single exclusive receipt."""

import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import duckdb
import joblib  # type: ignore[import-untyped]
import numpy as np
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from backend.app.ml.portable import SmoothMap, log_odds
from backend.app.ml.serving import Registry
from ml.src import evaluate_v2_0 as prior
from ml.src import evaluate_v2_1 as last
from ml.src.evaluate_policy_v1_1 import DATA, ROLES
from ml.src.evaluate_v1_2 import digest
from ml.src.graph_data import ENCODERS, PREFIX
from ml.src.train_benchmark import encode, feature_order, fit_arm
from shared.decision_policy import evaluate_batch
from shared.feature_spec import SCHEMA_HASH

D = "ieee-cis"
GAP = prior.base.CONFIG["embargo_sec"][D]
START = prior.base.BOUNDS[D][-1]
WORK = DATA / "v22"
BUNDLE = prior.base.BUNDLE / "v22"
LEGACY = prior.base.BUNDLE / "v12/runtime"
LOCK = WORK / "selection.json"
PROOF = WORK / "validation.json"
REPLAY = WORK / "replay.npz"
RESULT = WORK / "results.json"
RECEIPT = WORK / "score.started"
TREES = WORK / "trees.joblib"


def graph(role):
    return WORK / f"{role}.onnx"


def smooth(raw, y, amount, *, split, pooled=False):
    s, labels, usd = (np.asarray(v, dtype=float) for v in (raw, y, amount))
    if (
        split not in ("validation", "matured")
        or s.ndim != 1
        or labels.shape != s.shape
        or usd.shape != s.shape
        or not np.all((s >= 0) & (s <= 1))
        or not np.isfinite(usd).all()
        or (usd < 0).any()
        or not np.array_equal(np.unique(labels), [0, 1])
    ):
        raise ValueError("Finite, labeled calibration window required")
    score = log_odds(s)
    h = np.log1p(np.minimum(usd, 5000.0))
    center = float(h.mean())
    x = score[:, None] if pooled else np.column_stack((score, h - center))
    model = LogisticRegression(alpha=1.0, solver="lbfgs", tol=1e-10, max_iter=500).fit(x, labels)
    w = model.coef_[0]
    return SmoothMap((float(model.intercept_[0]), float(w[0]), 0.0 if pooled else float(w[1])), center)


def folds(t, gap, limit):
    """Expanding train, disjoint scoring windows. Both cuts exclude timestamp peers."""
    if not len(t) or gap <= 0 or np.any(np.diff(t) < 0) or max(t) >= limit:
        raise ValueError("Expected chronological prefix")
    cuts = np.searchsorted(t, t[(np.array([68, 76, 84, 92]) * len(t)) // 100]).tolist() + [len(t)]
    for start, mid, end in zip(cuts[:-2], cuts[1:-1], cuts[2:], strict=True):
        train = np.flatnonzero(t < t[start] - gap)
        cal = np.flatnonzero((t >= t[start]) & (t < t[mid] - gap))
        check = np.arange(mid, end)
        if not min(map(len, (train, cal, check))):
            raise ValueError("Insufficient history")
        yield train, cal, check


def risk(values):
    return float(np.mean(values) + 0.5 * np.std(values))


def verdict(checks, loss):
    return "PROMOTED" if len(checks) == 7 and all(checks) and loss < 242039.768 else "HOLD_MODEL_PROMOTION"


def grid():
    for arch, neural in (("DualONNX", 0.0), ("TriONNX", 0.2)):
        for w in (0.4, 0.5, 0.6, 0.7):
            for method in ("1D", "Smooth"):
                yield arch, [w, round(1 - w - neural, 1), neural], method


def train_net(x, y, t, train, val, path):
    # Keep the prior CUDA environment independent of serving and of the CPU training venv.
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as tmp:
        source = Path(tmp) / "fold.npz"
        np.savez(source, train=x[train], labels=y[train], val=x[val], last=t[train[-1]], first=t[val[0]], gap=GAP)
        subprocess.run(
            [
                "uv",
                "run",
                "--offline",
                "--python",
                "3.12",
                "--no-project",
                "--isolated",
                "--with",
                "torch",
                "--with",
                "onnx",
                "--with",
                "onnxruntime",
                "--with",
                "numpy",
                "--index",
                "https://download.pytorch.org/whl/cu130",
                "python",
                "-m",
                "ml.src.train_rolling_gpu",
                str(source),
            ],
            check=True,
        )
        path.write_bytes(source.with_suffix(".onnx").read_bytes())
        with np.load(source.with_suffix(".pred.npz"), allow_pickle=False) as data:
            return np.exp(-np.logaddexp(0.0, -data["raw"])), float(data["parity"])


def trees(x, y, tr):
    return {role: fit_arm(arm, x, y, tr, cpu_only=True, unweighted=True)[0] for arm, role in ROLES.items()}


def predict(raw, weights, y, a, n, method):
    scores = prior.mix(raw, weights)
    curve = smooth(scores[:n], y[:n], a[:n], split="validation", pooled=method == "1D")
    return curve.predict(scores[n:], a[n:])


def train():
    WORK.mkdir(exist_ok=True)
    if LOCK.exists() or TREES.exists():
        raise FileExistsError("Existing training or sealed selection")
    with duckdb.connect() as db:
        frame = db.read_parquet(str(PREFIX)).df()
    if len(frame) != prior.base.BOUNDS[D][0] or frame.tx_ts.max() >= START:
        raise ValueError("Wrong prefix")
    frame = frame.loc[frame.tx_ts <= prior.base.BOUNDS[D][-2]]
    t = frame.tx_ts.to_numpy(dtype=int)
    if t[-1] + GAP >= START:
        raise ValueError("Missing final embargo")
    y, a = frame.label.to_numpy(dtype=int), frame.TransactionAmt.to_numpy(dtype=float)
    grid_rows = [
        {"architecture": arch, "weights": weights, "method": method, "losses": []} for arch, weights, method in grid()
    ]
    boundaries = []
    for i, (tr, cal, check) in enumerate(folds(t, GAP, START), 1):
        x, _ = encode(frame, tr)
        val = np.r_[cal, check]
        raw = {k: prior.native(v, x[val]) for k, v in trees(x, y, tr).items()}
        raw["tabresnet"], error = train_net(x, y, t, tr, val, graph(f"fold{i}"))
        for row in grid_rows:
            point = predict(raw, row["weights"], y[val], a[val], len(cal), row["method"])
            metrics = prior.base.assess(y[check], point, a[check])
            row["losses"].append(metrics["loss"])
        proof = {
            "fold": i,
            "neural_parity": error,
            "windows": [[int(t[idx[0]]), int(t[idx[-1]]), len(idx), int(y[idx].sum())] for idx in (tr, cal, check)],
        }
        boundaries.append(proof)
        print(proof, flush=True)
    for row in grid_rows:
        row.update(mean=float(np.mean(row["losses"])), std=float(np.std(row["losses"])), risk=risk(row["losses"]))
    chosen = min(grid_rows, key=lambda m: m["risk"])
    print("Winner", chosen, flush=True)
    x, y, a, t, tr, val, early, late = prior.windows(D)
    gpu = json.loads(prior.GPU.read_text(encoding="utf-8"))[D]
    if (
        gpu["sha256"] != digest(prior.graph(D, "tabresnet"))
        or gpu["bytes"] != 146317
        or gpu["columns"] != feature_order()
        or gpu["max_abs_diff"] >= 1e-5
        or gpu["early_end"] != t[early[-1]]
        or gpu["early_end"] + GAP >= t[late[0]]
    ):
        raise ValueError("Unexpected v2.0 comparator")
    models = trees(x, y, tr)
    raw = {k: prior.native(v, x[val]) for k, v in models.items()}
    raw["tabresnet"], err = train_net(x, y, t, tr, val, graph("tabresnet"))
    # Witness only on the later embargoed window, never an input to selection.
    archived = prior.raw_scores(prior.sessions(D), x[late], gpu["columns"])["tabresnet"]
    k = np.searchsorted(val, late)
    old = 0.5 * raw["champion"][k] + 0.3 * raw["challenger"][k] + 0.2 * archived
    witness = {
        "archived_tri_ap": float(average_precision_score(y[late], old)),
        "fresh_tri_ap": float(average_precision_score(y[late], prior.mix(raw, [0.5, 0.3, 0.2])[k])),
        "start": int(t[late[0]]),
        "rows": len(late),
        "sha256": gpu["sha256"],
    }
    print("v2.0 neural witness", witness, flush=True)
    joblib.dump(
        {
            "models": models,
            "grid": grid_rows,
            "folds": boundaries,
            "witness": witness,
            "source": digest(PREFIX),
            "neural_parity": err,
            "neural": raw["tabresnet"],
        },
        TREES,
    )


def inputs():
    return {
        p.name: digest(p)
        for p in (
            PREFIX,
            ENCODERS,
            TREES,
            prior.base.LOCK,
            LEGACY / "metadata.json",
            graph("fold1"),
            graph("fold2"),
            graph("fold3"),
        )
    }


def validation_predictions(models, x, validation):
    raw = {k: prior.native(v, x[validation]) for k, v in models["models"].items()}
    raw["tabresnet"] = models["neural"]
    return raw


def lock():
    if any(f.exists() for f in (LOCK, RECEIPT, RESULT, REPLAY)):
        raise FileExistsError("Selection sealed")
    evidence = joblib.load(TREES)
    x, y, a, t, train_idx, val, _, _ = prior.windows(D)
    if evidence["source"] != digest(PREFIX) or t[val[-1]] + GAP >= START:
        raise ValueError("Invalid training input")
    chosen = min(evidence["grid"], key=lambda r: risk(r["losses"]))
    weights = chosen["weights"]
    for family, role in ROLES.items():
        prior.convert(evidence["models"][role], family, graph(role), {"feature_order": feature_order()})
    raw = validation_predictions(evidence, x, val)
    blend = prior.mix(raw, weights)
    method = chosen["method"]
    curve = smooth(blend, y[val], a[val], split="validation", pooled=method == "1D")
    legacy = Registry(LEGACY)
    incumbent = legacy.primary_scores(legacy.adapter.project(x[val]))
    selection = {
        "schema_hash": SCHEMA_HASH,
        "features": feature_order(),
        "inputs": inputs(),
        "grid": evidence["grid"],
        "folds": evidence["folds"],
        "witness": evidence["witness"],
        "policy": prior.base.fingerprint(),
        "chosen": {**chosen, "delta": 1.0},
        "training_n": len(train_idx),
        "validation_n": len(val),
        "test_start": START,
        "validation_range": [int(t[val[0]]), int(t[val[-1]])],
        "validation_positives": int(y[val].sum()),
        "train_positives": int(y[train_idx].sum()),
        "selection": "argmin mean(loss) + 0.5 * population std(loss)",
        "promotion": "7/7 and loss < 242039.768, mSPRT separate",
        "graphs": {k: digest(graph(k)) for k in raw},
        "ivap": prior.fit(blend, y[val], split="validation").dump(),
        "legacy_ivap": prior.fit(incumbent, y[val], split="validation").dump(),
        "smooth": asdict(curve),
        "background": np.median(x[train_idx], axis=0).tolist(),
    }
    with LOCK.open("x", encoding="utf-8") as out:
        json.dump(selection, out, sort_keys=True, allow_nan=False)
    print("LOCKED", digest(LOCK), chosen, selection["smooth"], flush=True)


def verify(expected):
    if digest(LOCK) != expected:
        raise ValueError("Selection digest mismatch")
    m = json.loads(LOCK.read_text(encoding="utf-8"))
    winner = min(m["grid"], key=lambda row: risk(row["losses"]))
    if (
        m["schema_hash"] != SCHEMA_HASH
        or m["features"] != feature_order()
        or m["policy"] != prior.base.fingerprint()
        or m["inputs"] != inputs()
        or m["chosen"] != {**winner, "delta": 1.0}
        or m["validation_range"][-1] + GAP >= START
        or any(digest(graph(k)) != v for k, v in m["graphs"].items())
    ):
        raise ValueError("Validation lock broken")
    return m


def validate(expected):
    from ml.src.pack_serving import pack_v22

    m = verify(expected)
    if RECEIPT.exists():
        raise FileExistsError("Already scored")
    proof = pack_v22(expected, m)
    reg = Registry(BUNDLE / "runtime")
    evidence = joblib.load(TREES)
    x, _, _, _, _, val, _, _ = prior.windows(D)
    rows = x[val]
    legacy = Registry(LEGACY)
    projected = legacy.adapter.project(rows)
    difference = float(abs(projected - rows[:, :12]).max())
    raw = validation_predictions(evidence, x, val)
    errors = {}
    for k, net in reg.sessions.items():
        out = net.run(None, {"features": rows})[0]
        point = np.exp(-np.logaddexp(0.0, -out[:, 0].astype(float))) if k == "tabresnet" else out[:, 1]
        errors[k] = float(abs(raw[k] - point).max())
    blend = prior.mix(raw, m["chosen"]["weights"])
    curve = SmoothMap(**m["smooth"])
    calibrated = curve.predict(blend, rows[:, 0])
    errors["calibrated"] = float(abs(calibrated - reg.primary_scores(rows)).max())
    timings: dict[str, list] = {k: [] for k in ("inference", "calibration", "legacy_inference", "legacy_attribution")}
    for i in range(1000):
        start = perf_counter_ns()
        reg.predict("champion", rows[i : i + 1])
        timings["inference"].append((perf_counter_ns() - start) / 1e6)
        score, usd = float(log_odds(blend[i])), float(rows[i, 0])
        start = perf_counter_ns()
        result = curve.scalar(score, usd)
        timings["calibration"].append((perf_counter_ns() - start) / 1e6)
        if abs(result - calibrated[i]) >= 1e-6:
            raise ValueError("Calibration parity")
        start = perf_counter_ns()
        legacy.predict("champion", projected[i : i + 1])
        timings["legacy_inference"].append((perf_counter_ns() - start) / 1e6)
        if i < 100:
            start = perf_counter_ns()
            legacy.contributions("champion", projected[i : i + 1])
            timings["legacy_attribution"].append((perf_counter_ns() - start) / 1e6)
    proof.update({k + "_p95_ms": float(np.percentile(v, 95)) for k, v in timings.items()})
    proof.update(
        lock=expected,
        validation_rows=len(rows),
        errors=errors,
        max_abs_diff=max(errors.values()),
        projection_error=difference,
        width=len(reg.order),
        runtime={p.name: digest(p) for p in (BUNDLE / "runtime").iterdir() if p.is_file()},
    )
    print(proof, flush=True)
    if (
        proof["max_abs_diff"] >= 1e-5
        or proof["calibration_p95_ms"] >= 0.01
        or difference != 0
        or proof["attribution_error"] >= 1e-5
        or proof["width"] != 16
        or proof["inference_p95_ms"] >= 1
    ):
        raise ValueError("Invalid validation proof")
    prior.base.save_json(PROOF, proof)


def score(expected):
    """Open the IEEE-CIS cohort once. Reports and monitoring only consume cached predictions."""
    from ml.src.reference import load_reference

    selection = verify(expected)
    proof = json.loads(PROOF.read_text(encoding="utf-8"))
    runtime = BUNDLE / "runtime"
    if (
        proof["lock"] != expected
        or proof["max_abs_diff"] >= 1e-5
        or proof["attribution_error"] >= 1e-5
        or any(digest(runtime / k) != v for k, v in proof["runtime"].items())
    ):
        raise ValueError("Invalid export evidence")
    challenger, incumbent = Registry(runtime), Registry(LEGACY)
    if (
        challenger.ensemble["smooth"] != selection["smooth"]
        or challenger.ensemble["weights"] != selection["chosen"]["weights"]
        or challenger.ensemble["lock_sha256"] != expected
    ):
        raise ValueError("Serving mismatch")
    if RESULT.exists() or REPLAY.exists():
        raise FileExistsError("Completed evaluation")
    with RECEIPT.open("x", encoding="utf-8") as out:
        out.write(expected)
    archive = json.loads(last.RESULT.read_text(encoding="utf-8"))
    if archive["replay_sha256"] != digest(last.REPLAY):
        raise ValueError("Historical replay changed")
    x = load_reference(prior.BUNDLE).astype(np.float32)
    with np.load(last.REPLAY, allow_pickle=False) as old:
        t, a, y = old["time"], old["amount"], old["label"]
        if (
            x.shape != (88581, 16)
            or len(t) != len(x)
            or t[0] != START
            or np.any(np.diff(t) < 0)
            or not np.array_equal(a.astype(np.float32), x[:, 0])
            or not np.array_equal(x[:, 2], old["card"])
            or not np.array_equal(x[:, 3], old["addr"])
        ):
            raise ValueError("Cohort misalignment")
        p12 = incumbent.primary_scores(incumbent.adapter.project(x))
        p22, lo, hi = challenger.estimate(x)
        np.savez(
            REPLAY,
            time=t,
            amount=a,
            label=y,
            card=x[:, 2],
            addr=x[:, 3],
            logistic=old["logistic"],
            rank=old["rank"],
            v12=p12,
            native12=old["v12"],
            v20=old["v20"],
            v21=old["prob"],
            v22=p22,
            width=hi - lo,
        )
    print("Single pass cached", len(t), digest(REPLAY), flush=True)
    report(expected)


def report(expected):
    from ml.src.drift_monitor import chronological_windows
    from ml.src.shadow_msprt import MSPRT

    verify(expected)
    if RECEIPT.read_text(encoding="utf-8") != expected or RESULT.exists():
        raise ValueError("Invalid or spent evaluation receipt")
    proof = json.loads(PROOF.read_text(encoding="utf-8"))
    with np.load(REPLAY, allow_pickle=False) as data:
        t, y, a = data["time"], data["label"], data["amount"]
        cards = np.array(
            [
                f"card_{int(c)}_addr_{int(z) if z >= 0 else 'missing'}"
                for c, z in zip(data["card"], data["addr"], strict=True)
            ]
        )
        points = {
            "Always-Approve": np.zeros(len(y)),
            "Logistic": data["logistic"],
            **{"v" + k[1] + "." + k[2]: data[k] for k in ("v12", "v20", "v21", "v22")},
        }
        scores = {**points, "Logistic": data["rank"]}
        old_error = float(abs(data["native12"] - points["v1.2"]).max())
    actions = {k: evaluate_batch(p, a)[0] for k, p in points.items()}
    intervals = prior.base.intervals(y, scores, 1000)
    models = {}
    for name, rank in scores.items():
        metrics = prior.base.assess(y, points[name], a, actions=actions[name])
        models[name] = {
            **metrics,
            **intervals[name],
            "ap": float(average_precision_score(y, rank)),
            "precision100": prior.base.precision_at(y, rank, cards),
            "bias": metrics["slices"][-1]["bias"],
        }
        print(name, metrics["loss"], models[name]["bias"], flush=True)
    for ref, loss in (("v1.2", 242039.768), ("v2.0", 243470.814), ("v2.1", 245574.894)):
        if abs(models[ref]["loss"] - loss) > 1e-3:
            raise ValueError("Comparator loss changed")
    candidate = models["v2.2"]
    parity = proof["max_abs_diff"] < 1e-5 and proof["attribution_error"] < 1e-5 and proof["inference_p95_ms"] < 1
    checks = prior.base.promotion({**models, "LightGBM": candidate}, parity, prior.base.policy_parity())["checks"]
    checks["slices"] = all(row["ok"] for row in candidate["slices"])
    status = verdict(list(checks.values()), candidate["loss"])
    trial = MSPRT()
    for prev, new, label, usd in zip(actions["v1.2"], actions["v2.2"], y, a, strict=True):
        trial.update(str(prev), str(new), int(label), float(usd))
    windows = []
    for w in chronological_windows(t):
        row: dict = {"n": len(w), "start": int(t[w[0]]), "end": int(t[w[-1]])}
        for name in ("v1.2", "v2.2"):
            metrics = prior.base.assess(y[w], points[name][w], a[w])
            row[name] = {"loss": metrics["loss"], "bias": metrics["slices"][-1]["bias"], "ece": metrics["ece"]}
        windows.append(row)
    prior.base.save_json(
        RESULT,
        {
            "n": len(y),
            "models": models,
            "windows": windows,
            "checks": checks,
            "legacy_error": old_error,
            "promotion_status": status,
            "msprt": asdict(trial.result()),
            "lock_sha256": expected,
            "replay_sha256": digest(REPLAY),
        },
    )
    print(status, checks, trial.result(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for stage in ("train", "lock"):
        commands.add_parser(stage)
    for stage in ("validate", "score", "report"):
        commands.add_parser(stage).add_argument("expected")
    args = parser.parse_args()
    if args.phase == "train":
        train()
    elif args.phase == "lock":
        lock()
    else:
        {"validate": validate, "score": score, "report": report}[args.phase](args.expected)
