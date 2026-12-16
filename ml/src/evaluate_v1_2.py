"""Freeze validation finalists before a single paired holdout pass. Keep WAVE_07 evidence intact."""

import hashlib
import json
from time import perf_counter_ns

import joblib  # type: ignore[import-untyped]
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from scipy.optimize import minimize  # type: ignore[import-untyped]
from scipy.special import expit  # type: ignore[import-untyped]
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from backend.app.ml.portable import AmountMap, calibrated, load_map, log_odds
from backend.app.ml.serving import BRANCHES, ensemble_scores
from ml.src import evaluate_policy_v1_1 as base
from ml.src.calibrate_and_policy import Calibration
from shared.decision_policy import evaluate_batch
from shared.feature_spec import ROOT

LOCK = base.DATA / "ceiling.lock.json"
RESULT = base.DATA / "ceiling.json"
REPLAY = base.DATA / "ceiling.replay.npz"
RECEIPT = base.DATA / "ceiling.started"
GPU = base.DATA / "tabresnet.validation.json"
PRIOR = base.DATA / "policy_v12.lock.joblib"
ARMS = ("LightGBM", "XGBoost")
GATES = ("pr_auc", "vs_logistic", "vs_approve", "actions", "onnx", "policy", "slices")


def promote(rc, finalists):
    """No re-ranking on holdout. Both dollar loss and absolute high-ticket bias must improve."""
    for m in finalists:
        if (
            set(m["checks"]) == set(GATES)
            and all(m["checks"].values())
            and m["loss"] < rc["loss"]
            and m["bias"] is not None
            and rc["bias"] is not None
            and abs(m["bias"] - 1) < abs(rc["bias"] - 1)
        ):
            return m
    return rc


def fit_amount(z, y, amount, *, split):
    if (
        split != "validation"
        or not np.array_equal(np.unique(y), [0, 1])
        or not np.isfinite(z).all()
        or not np.all((amount >= 0) & (amount <= 1e6))
    ):
        raise ValueError("Binary validation labels and valid amounts required")
    # Linear interpolation of positive slopes at both ends enforces monotonicity everywhere.
    domain = np.log1p(1e6)
    t = np.log1p(amount) / domain
    design = np.column_stack([np.ones(len(z)), z * (1 - t), t, z * t])
    maps = {}
    for key, weight in (("unweighted", np.ones(len(z))), ("log1p", np.log1p(amount)), ("sqrt", np.sqrt(amount))):
        w = weight / weight.mean()

        def objective(beta, w=w):
            pred = design @ beta
            penalty = beta.copy()
            penalty[0] = 0
            return (
                w @ (np.logaddexp(0, pred) - y * pred) + 0.5 * (penalty @ penalty),
                design.T @ (w * (expit(pred) - y)) + penalty,
            )

        fit = minimize(
            objective,
            [0.0, 1.0, 0.0, 1.0],
            method="L-BFGS-B",
            jac=True,
            bounds=[(None, None), (1e-4, None), (None, None), (1e-4, None)],
            options={"maxiter": 500},
        )
        if not fit.success:
            raise ValueError("Amount calibration did not converge")
        a, b, c, d = fit.x.tolist()
        maps[key] = AmountMap((a, b, c / domain, (d - b) / domain))
    return maps


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrations(raw, y, amount, *, split):
    if split != "validation" or len(np.unique(y)) != 2 or not np.all(np.isfinite(amount) & (amount >= 0)):
        raise ValueError("Require validation observations from both classes")
    result = {}
    for name, weights in (("unweighted", None), ("log1p", np.log1p(amount)), ("sqrt", np.sqrt(amount))):
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y, sample_weight=weights)
        sig = LogisticRegression(alpha=1e-6, max_iter=500).fit(raw[:, None], y, sample_weight=weights)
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


def describe(cal):
    if isinstance(cal, AmountMap):
        return {"name": "amount", "beta": list(cal.beta)}
    if cal.name == "isotonic":
        return {
            "name": "isotonic",
            "x": cal.model.X_thresholds_.tolist(),
            "y": cal.model.y_thresholds_.tolist(),
            "gain": 10,
        }
    return {
        "name": "sigmoid",
        "slope": float(cal.model.coef_[0, 0]) if cal.name == "sigmoid" else None,
        "intercept": float(cal.model.intercept_[0]) if cal.name == "sigmoid" else 0.0,
    }


def graph_paths(dataset):
    primary = dataset == "ieee-cis"
    return {
        **{
            key: (base.BUNDLE / (key + ".onnx") if primary else base.DATA / ("ulb_" + key + ".onnx"))
            for key in BRANCHES[:2]
        },
        "tabresnet": base.BUNDLE / "tabresnet.onnx" if primary else base.DATA / "ulb_tabresnet.onnx",
    }


def sessions(dataset):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return {
        k: ort.InferenceSession(p.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])
        for k, p in graph_paths(dataset).items()
    }


def nn_input(x, columns):
    if x.shape[1] in (12,16):
        return x
    return np.ascontiguousarray(x[:, [28 if k == "Amount" else int(k[1:]) - 1 for k in columns]])


def raw_predictions(x, entries, net, columns):
    raw = {base.ROLES[k]: entries[k]["model"].predict_proba(x)[:, 1].astype(float) for k in ARMS}
    raw["tabresnet"] = net.run(None, {"features": nn_input(x, columns)})[0].ravel().astype(float)
    return raw


def candidates(raw, y, a):
    result = {}
    for key, r in raw.items():
        p, z = (expit(r), r) if key == "tabresnet" else (r, log_odds(r))
        result[key] = {
            **calibrations(p, y, a, split="validation"),
            **{"amount/" + k: v for k, v in fit_amount(z, y, a, split="validation").items()},
        }
    return result


def rank(m):
    return (m["loss"], abs(m["bias"] - 1) if m["bias"] is not None else float("inf"))


def search(dataset, entries, gpu):
    x, y, a, t, train, val, _ = base.partition(dataset, holdout=False)
    background = np.median(x[train], axis=0).tolist()
    x, y, a, t = x[val], y[val], a[val], t[val]
    boundary = t[len(t) // 2]
    gap = base.CONFIG["embargo_sec"][dataset]
    fit, check = t < boundary - gap, t >= boundary
    if (
        t[fit].max() + gap > t[check].min()
        or gpu["early_end"] != t[fit].max()
        or any(len(np.unique(y[mask])) != 2 for mask in (fit, check))
    ):
        raise ValueError("Invalid validation split")
    nets = sessions(dataset)
    raw = raw_predictions(x, entries, nets["tabresnet"], gpu["columns"])
    maps = candidates({k: v[fit] for k, v in raw.items()}, y[fit], a[fit])
    target, amount = y[check], a[check]
    high = amount >= 500
    labels = int(target[high].sum())
    _, costs = evaluate_batch(target, amount)

    def measure(p):
        actions, _ = evaluate_batch(np.minimum(p, 1), amount)
        loss = np.where(actions == "APPROVE", costs[:, 0], np.where(actions == "REVIEW", costs[:, 1], costs[:, 2]))
        return {"loss": float(loss.sum()), "bias": float(p[high].sum() / labels) if labels else None}

    scores = {
        k: {
            name: calibrated(load_map(describe(cal)), raw[k][check], amount, k == "tabresnet")
            for name, cal in opts.items()
        }
        for k, opts in maps.items()
    }
    family = entries["LightGBM"]["cal"].name
    reference = measure(raw["champion"][check] if family == "raw" else scores["champion"][family + "/unweighted"])
    finalists = []
    for dimension in ("1D", "2D"):
        # Screen each branch within each dimension on late validation; then exhaust the 0.1 simplex.
        chosen = {
            k: min(
                (s for s in values if s.startswith("amount/") == (dimension == "2D")),
                key=lambda name: rank(measure(values[name])),
            )
            for k, values in scores.items()
        }
        p, q, r = (scores[k][chosen[k]] for k in BRANCHES)
        for architecture in ("DualONNX", "TriONNX"):
            grid = []
            for i in range(1, 10):
                for k in [0] if architecture == "DualONNX" else range(1, 10 - i):
                    weights = [i / 10, (10 - i - k) / 10, k / 10]
                    metrics = measure(weights[0] * p + weights[1] * q + weights[2] * r)
                    grid.append(dict(weights=weights, **metrics))
            valid = [m for m in grid if m["bias"] is not None and abs(m["bias"] - 1) < abs(reference["bias"] - 1)]
            winner = min(valid or grid, key=rank)
            finalists.append(
                dict(
                    name=architecture + "-" + dimension,
                    architecture=architecture,
                    calibration={k: chosen[k] for k, w in zip(BRANCHES, winner["weights"], strict=True) if w},
                    grid_n=len(grid),
                    **winner,
                )
            )
    fitted = candidates(raw, y, a)
    for record in finalists:
        record["maps"] = {k: describe(fitted[k][name]) for k, name in record["calibration"].items()}
    return {
        "fit_n": int(fit.sum()),
        "check_n": int(check.sum()),
        "fit_end": int(t[fit].max()),
        "check_start": int(boundary),
        "reference": reference,
        "background": background,
        "finalists": sorted(finalists, key=rank),
        "graphs": {k: p.name + "#" + digest(p) for k, p in graph_paths(dataset).items()},
        "gpu": gpu,
    }


def lock():
    if any(p.exists() for p in (LOCK, RESULT, RECEIPT)):
        raise FileExistsError("Selection exists")
    from ml.src.export_onnx import convert

    policy, entries = joblib.load(base.LOCK)
    gpu = json.loads(GPU.read_text(encoding="utf-8"))
    if policy != base.fingerprint() or joblib.load(PRIOR)[0] != digest(base.LOCK):
        raise ValueError("Policy or previous selection mismatch")
    data = {}
    for d in base.BOUNDS:
        if d == "ulb":
            for arm in ARMS:
                convert(
                    entries[d][arm]["model"], arm, graph_paths(d)[base.ROLES[arm]], {"feature_order": list(range(29))}
                )
        if digest(ROOT / gpu[d]["path"]) != gpu[d]["sha256"] or not gpu[d]["max_abs_diff"] < 1e-5:
            raise ValueError("Invalid GPU evidence")
        data[d] = search(d, entries[d], gpu[d])
        print(d, "rc1", data[d]["reference"], flush=True)
        for m in data[d]["finalists"]:
            print(m["name"], m["weights"], m["calibration"], rank(m), flush=True)
    with LOCK.open("x", encoding="utf-8") as stream:
        json.dump(
            {"native": digest(base.LOCK), "prior": digest(PRIOR), "policy": policy, "selection": data},
            stream,
            sort_keys=True,
            allow_nan=False,
        )
    print("LOCKED", digest(LOCK), flush=True)


def verify(expected):
    if digest(LOCK) != expected:
        raise ValueError("Selection digest mismatch")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    if (
        locked["native"] != digest(base.LOCK)
        or locked["prior"] != digest(PRIOR)
        or locked["policy"] != base.fingerprint()
    ):
        raise ValueError("Inputs changed after selection")
    for d, selection in locked["selection"].items():
        for k, path in graph_paths(d).items():
            if selection["graphs"][k] != path.name + "#" + digest(path):
                raise ValueError("Graph changed after selection")
    return locked["selection"]


def configurations(entries, prior, selection):
    w = prior["choice"]["w"]
    return [
        {"name": "rc1", "weights": [1, 0, 0], "maps": {"champion": describe(entries["LightGBM"]["cal"])}},
        {"name": "wave07", "weights": [w, 1 - w, 0], "maps": {k: describe(v) for k, v in prior["maps"].items()}},
        *selection["finalists"],
    ]


def predict_graphs(nets, x, nn, amount, config, raw):
    maps = {k: load_map(m) for k, m in config["maps"].items()}
    weights = config["weights"]
    expected = sum(
        w * calibrated(maps[k], raw[k], amount, k == "tabresnet") for k, w in zip(BRANCHES, weights, strict=True) if w
    )

    def run(i):
        return ensemble_scores(nets, x[i], weights, maps, neural_rows=nn[i], amount=amount[i])

    output = run(slice(None))
    times = []
    for i in range(1000):
        start = perf_counter_ns()
        run(slice(i, i + 1))
        times.append((perf_counter_ns() - start) / 1e6)
    return (
        np.minimum(expected, 1.0),
        output,
        {"max_abs_diff": float(np.max(abs(expected - output))), "p95_ms": float(np.percentile(times, 95))},
    )


def evaluate(dataset, entries, prior, selection):
    x, y, a, t, _, _, cards = base.partition(dataset, holdout=True)
    if len(y) != {"ieee-cis": 88581, "ulb": 42724}[dataset]:
        raise ValueError("Unexpected holdout count")
    columns = selection["gpu"]["columns"]
    nets = sessions(dataset)
    raw = raw_predictions(x, entries, nets["tabresnet"], columns)
    nn = nn_input(x, columns)
    amount = x[:, 0 if dataset == "ieee-cis" else -1].astype(float)
    logistic = entries["Logistic"]
    scores = {"Logistic": logistic["model"].predict_proba(x)[:, 1].astype(float)}
    models = {"Logistic": base.assess(y, logistic["cal"].predict(scores["Logistic"]), a)}
    onnx = {}
    for config in configurations(entries, prior, selection):
        name = config["name"]
        p, onnx[name], parity = predict_graphs(nets, x, nn, amount, config, raw)
        # Preserve the historical pre-calibration ranking for rc1 and Logistic.
        scores[name] = raw["champion"] if name == "rc1" else p
        result = base.assess(y, p, a)
        models[name] = dict(result, name=name, bias=result["slices"][-1]["bias"], **parity)
    intervals = base.intervals(y, scores, base.CONFIG["bootstrap_resamples"])
    policy_ok = base.policy_parity()
    for name, m in models.items():
        m.update(
            intervals[name],
            ap=float(average_precision_score(y, scores[name])),
            precision100=base.precision_at(y, scores[name], cards),
        )
        if name == "Logistic":
            continue
        parity_ok = m["max_abs_diff"] < 1e-5 and m["p95_ms"] < 0.5
        m["checks"] = base.promotion(
            {"LightGBM": m, "Logistic": models["Logistic"], "Always-Approve": {"loss": float(y @ a)}},
            parity_ok,
            policy_ok,
        )["checks"]
        m["checks"]["slices"] = all(s["ok"] for s in m["slices"])
    winner = promote(models["rc1"], [models[r["name"]] for r in selection["finalists"]])
    if dataset == "ieee-cis":
        np.savez(REPLAY, time=t, prob=onnx[winner["name"]])
    print(dataset, len(y), winner["name"], flush=True)
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "models": models,
        "winner": winner["name"],
        "activate_blend": winner["name"] != "rc1",
    }


def score(expected):
    selection = verify(expected)
    if RESULT.exists():
        raise FileExistsError("Already evaluated")
    _, entries = joblib.load(base.LOCK)
    _, _, prior = joblib.load(PRIOR)
    with RECEIPT.open("x", encoding="utf-8") as stream:
        stream.write(expected)
    results = {d: evaluate(d, entries[d], prior[d], selection[d]) for d in base.BOUNDS}
    base.save_json(RESULT, {"lock_sha256": expected, "holdout": results, "replay_sha256": digest(REPLAY)})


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
