"""v2 selection on development data and a one-time, locked holdout evaluation."""

import json
from dataclasses import asdict
from time import perf_counter_ns

import joblib  # type: ignore[import-untyped]
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from backend.app.ml.portable import IntervalMap, load_map
from backend.app.ml.serving import BRANCHES
from ml.src import evaluate_policy_v1_1 as base
from ml.src.evaluate_v1_2 import calibrations, describe, digest, nn_input
from ml.src.export_onnx import convert
from ml.src.graph_data import ENCODERS, WORK, development, materialize
from ml.src.train_benchmark import feature_order, fit_arm
from ml.src.venn_abers import fit
from shared.decision_policy import evaluate_batch
from shared.feature_spec import SCHEMA_HASH

BUNDLE = base.BUNDLE / "v20"
LOCK = WORK / "selection.json"
RESULT = WORK / "results.json"
REPLAY = WORK / "replay.npz"
RECEIPT = WORK / "score.started"
TREES = WORK / "trees_bounded.joblib"
GPU = WORK / "tabresnet.validation.json"


def graph(dataset, role):
    return WORK / f"{dataset}.{role}.onnx"


def sessions(dataset):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return {
        k: ort.InferenceSession(graph(dataset, k).read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])
        for k in BRANCHES
    }


def native(tree, x):
    if hasattr(tree, "booster_"):
        return tree.booster_.predict(x, num_threads=4)
    return tree.predict_proba(x)[:, 1].astype(float)


def windows(d):
    x, y, a, t, tr, val, _ = development(d)
    boundary = t[val[len(val) // 2]]
    early = val[t[val] < boundary - base.CONFIG["embargo_sec"][d]]
    late = val[t[val] >= boundary]
    if t[late].max() >= base.BOUNDS[d][-1] or t[early].max() + base.CONFIG["embargo_sec"][d] > t[late].min():
        raise ValueError("Temporal leakage")
    return x, y, a, t, tr, val, early, late


def fit_tree(arm, x, y, tr, mono):
    # Extreme class weights on the ULB stress set can yield cancelling six-digit
    # leaf outputs. Bound individual updates before the float32 export.
    limit = 3.0 if arm == "LightGBM" and x.shape[1] == 29 else None
    return fit_arm(arm, x, y, tr, cpu_only=True, monotone=mono, max_delta_step=limit)[0]


def train_trees():
    if LOCK.exists() or TREES.exists():
        raise FileExistsError("Trees already frozen")
    selection = {}
    for dataset in base.BOUNDS:
        x, y, a, _t, tr, val, early, late = windows(dataset)
        ieee = dataset == "ieee-cis"
        fields = feature_order() if ieee else [f"V{i}" for i in range(1, 29)] + ["Amount"]
        # ULB lacks entity IDs. Do not assign risk directions to anonymous PCA axes.
        constraints = [int(k.startswith(("distinct_", "device_distinct", "device_tx", "card_tx"))) for k in fields]
        entries = {}
        for arm, role in base.ROLES.items():
            results = []
            for mono in [None, constraints] if ieee else [None]:
                tree = fit_tree(arm, x, y, tr, mono)
                raw = native(tree, x[early])
                scores = native(tree, x[late])
                mapping = calibrations(raw, y[early], a[early], split="validation")["isotonic/sqrt"]
                m = base.assess(y[late], mapping.predict(scores), a[late])
                results.append(
                    (
                        tree,
                        {"constraints": mono, "loss": m["loss"], "ap": float(average_precision_score(y[late], scores))},
                    )
                )
            tree, chosen = min(results, key=lambda r: r[1]["loss"])
            cal = calibrations(native(tree, x[val]), y[val], a[val], split="validation")["isotonic/sqrt"]
            entries[role] = {"model": tree, "cal": cal, "choice": chosen, "comparison": [r[1] for r in results]}
            convert(tree, arm, graph(dataset, role), {"feature_order": fields})
            print(dataset, arm, entries[role]["comparison"], "chose monotone", bool(chosen["constraints"]), flush=True)
        selection[dataset] = entries
    joblib.dump(selection, TREES)


def grid():
    yield "LightGBM", [1.0, 0.0, 0.0]
    for i in range(1, 10):
        yield "DualONNX", [i / 10, (10 - i) / 10, 0.0]
    for i in range(1, 5):
        for k in range(1, 5 - i):
            yield "TriONNX", [i / 5, (5 - i - k) / 5, k / 5]


def raw_scores(nets, x, columns):
    raw = {}
    for key in BRANCHES:
        neural = key == "tabresnet"
        matrix = nn_input(x, columns) if neural else x
        r = nets[key].run(None, {"features": matrix})[0][:, 0 if neural else 1].astype(float)
        raw[key] = np.exp(-np.logaddexp(0.0, -r)) if neural else r
    return raw


def mix(raw, weights):
    return sum(w * raw[k] for k, w in zip(BRANCHES, weights, strict=True) if w)


def decisions(p, amount, width, delta):
    actions = evaluate_batch(p, amount)[0]
    actions[(actions == "APPROVE") & (amount >= 500) & (width > delta)] = "REVIEW"
    return actions


def ranking(m):
    return (not m["feasible"], m["loss"], abs(m["bias"] - 1), -m["ap"])


def select(dataset, entries, gpu):
    if digest(graph(dataset, "tabresnet")) != gpu["sha256"] or gpu["max_abs_diff"] >= 1e-5:
        raise ValueError("Missing neural evidence")
    x, y, a, t, tr, val, early, late = windows(dataset)
    if t[early].max() != gpu["early_end"]:
        raise ValueError("GPU split mismatch")
    nets = sessions(dataset)
    raw = raw_scores(nets, x[val], gpu["columns"])
    for k, entry in entries.items():
        diff = float(abs(native(entry["model"], x[val]) - raw[k]).max())
        print(dataset, k, "Validation ONNX error", diff, flush=True)
        if diff >= 1e-5:
            raise ValueError("ONNX parity")
    fit_idx = np.searchsorted(val, early)
    check = np.searchsorted(val, late)
    target, amount = y[late], a[late]
    high = amount >= 500
    cost = evaluate_batch(target, amount)[1]

    def measure(p, width, threshold):
        action = decisions(p, amount, width, threshold)
        loss = np.where(action == "APPROVE", cost[:, 0], np.where(action == "REVIEW", cost[:, 1], cost[:, 2]))
        review = float(np.mean(action == "REVIEW"))
        block = float(np.mean(action == "BLOCK"))
        return {
            "loss": float(loss.sum()),
            "high_loss": float(loss[high].sum()),
            "review": review,
            "block": block,
            "bias": float(p[high].sum() / max(1, int(target[high].sum()))),
            "feasible": review <= base.GUARDS["max_review_rate_holdout"]
            and block <= base.GUARDS["max_block_rate_holdout"],
        }

    calibrated_scores = {}
    choices = {}
    for key in BRANCHES:
        options = calibrations(raw[key][fit_idx], y[early], a[early], split="validation")
        preds = {k: v.predict(raw[key][check]) for k, v in options.items()}
        choice = min(preds, key=lambda k: measure(preds[k], 0, 1)["loss"])
        choices[key] = choice
        calibrated_scores[key] = preds[choice]
    records: dict[str, list] = {}
    for arch, weights in grid():
        scores = mix(raw, weights)
        # ULB has very few validation positives. Coarsen the IVAP input
        # into fixed milliprobability bins before both fit and prediction.
        if dataset == "ulb":
            scores = np.round(scores, 3)
        va = fit(scores[fit_idx], y[early], split="validation")
        lo, hi = va.bounds(scores[check])
        for method, p in (("1D", np.minimum(mix(calibrated_scores, weights), 1)), ("Venn-Abers", hi / (1 - lo + hi))):
            trials = [
                dict(delta=d, **measure(p, hi - lo, d))
                for d in ([1.0, 0.10, 0.05, 0.025, 0.01, 0.005, 0.002, 0.001, 0.0] if method == "Venn-Abers" else [1.0])
            ]
            result = min(trials, key=lambda m: (not m["feasible"], m["loss"], -m["delta"]))
            name = arch + "-" + method
            records.setdefault(name, []).append(
                dict(
                    name=name,
                    architecture=arch,
                    weights=weights,
                    method=method,
                    ap=float(average_precision_score(target, p)),
                    unadjusted_high_loss=trials[0]["high_loss"],
                    **result,
                )
            )
    finalists = sorted((min(rows, key=ranking) for rows in records.values()), key=ranking)
    chosen = finalists[0]
    maps = {k: describe(calibrations(raw[k], y[val], a[val], split="validation")[choices[k]]) for k in BRANCHES}
    blend = mix(raw, chosen["weights"])
    decimals = 3 if dataset == "ulb" else None
    va = fit(blend if decimals is None else np.round(blend, decimals), y[val], split="validation").dump()
    size = len(json.dumps(va, separators=(",", ":")).encode("utf-8"))
    if size >= 50000:
        raise ValueError(f"IVAP table too large: {size}")
    for m in finalists:
        print(dataset, m["name"], m["weights"], m["delta"], m["loss"], m["bias"], m["review"], flush=True)
    return {
        "chosen": chosen,
        "ivap_decimals": decimals,
        "finalists": finalists,
        "fit_end": int(t[early].max()),
        "check_start": int(t[late].min()),
        "check_end": int(t[late].max()),
        "test_start": base.BOUNDS[dataset][-1],
        "training_n": len(tr),
        "validation_n": len(val),
        "background": np.median(x[tr], axis=0).tolist(),
        "graphs": {k: digest(graph(dataset, k)) for k in BRANCHES},
        "trees": {k: v["comparison"] for k, v in entries.items()},
        "gpu": gpu,
        "calibration": choices,
        "maps": maps,
        "ivap": va,
        "va_bytes": size,
    }


def inputs():
    return {
        p.name: digest(p)
        for p in (base.LOCK, base.DATA / "ceiling.lock.json", TREES, GPU, ENCODERS, WORK / "development.parquet")
    }


def lock():
    if LOCK.exists() or RECEIPT.exists() or RESULT.exists():
        raise FileExistsError("Already selected")
    trees = joblib.load(TREES)
    gpu = json.loads(GPU.read_text(encoding="utf-8"))
    selection = {d: select(d, trees[d], gpu[d]) for d in base.BOUNDS}
    with LOCK.open("x", encoding="utf-8") as out:
        json.dump(
            {
                "schema_hash": SCHEMA_HASH,
                "policy": base.fingerprint(),
                "selection": selection,
                "inputs": inputs(),
                "reference": {"ieee-cis": "DualONNX-1D", "ulb": "rc1"},
            },
            out,
            sort_keys=True,
            allow_nan=False,
        )
    print("LOCKED", digest(LOCK), flush=True)


def verify(expected):
    info = json.loads(LOCK.read_text(encoding="utf-8"))
    if (
        digest(LOCK) != expected
        or info["schema_hash"] != SCHEMA_HASH
        or info["policy"] != base.fingerprint()
        or inputs() != info["inputs"]
    ):
        raise ValueError("Invalid selection evidence")
    for d, m in info["selection"].items():
        if any(digest(graph(d, k)) != v for k, v in m["graphs"].items()):
            raise ValueError("Changed ONNX graph")
    return info["selection"]


def heldout(d):
    if d == "ulb":
        x, y, a, t, _, _, cards = base.partition(d, holdout=True)
        return x, y, a, t, cards
    import duckdb

    offset, *_, start = base.BOUNDS[d]
    source = WORK / "all.parquet"
    materialize(source, development=False)
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.read_parquet(str(source)).limit(1000000000, offset).df()
    if rows.tx_ts.min() != start or not rows.tx_ts.is_monotonic_increasing:
        raise ValueError("Unexpected IEEE-CIS holdout")
    cards = (
        "card_" + rows.card1.astype(str) + "_addr_" + rows.addr1.astype("Int64").astype("string").fillna("missing")
    ).to_numpy()
    for k, m in json.loads(ENCODERS.read_text(encoding="utf-8")).items():
        rows[k] = rows[k].map(m)
    return (
        rows[feature_order()].fillna(-1).to_numpy(dtype=np.float32),
        rows.label.to_numpy(dtype=int),
        rows.TransactionAmt.to_numpy(dtype=float),
        rows.tx_ts.to_numpy(),
        cards,
    )


def previous(d, entries, x):
    raw = {k: native(entries[arm]["model"], x) for arm, k in base.ROLES.items()}
    if d == "ulb":
        return entries["LightGBM"]["cal"].predict(raw["champion"]), raw["champion"]
    frozen = json.loads((base.DATA / "ceiling.lock.json").read_text(encoding="utf-8"))
    winner = next(m for m in frozen["selection"][d]["finalists"] if m["name"] == "DualONNX-1D")
    point = mix({k: load_map(winner["maps"][k]).predict(r) for k, r in raw.items()}, winner["weights"])
    return point, point


def evaluate(d, m, entries, old, proof):
    from backend.app.ml.serving import prediction
    from ml.src.reference import write_reference
    from ml.src.shadow_msprt import MSPRT

    x, y, a, t, cards = heldout(d)
    ieee = d == "ieee-cis"
    if len(y) != (88581 if ieee else 42724):
        raise ValueError("Unexpected holdout size")
    prior_x = np.ascontiguousarray(x[:, :12]) if ieee else x
    if ieee:
        # An identity check binds every row of the comparison to the original feature snapshot.
        with np.load(base.DATA / "serving_samples.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(prior_x, data["test"])
    logit = old["Logistic"]
    raw_logistic = logit["model"].predict_proba(prior_x)[:, 1]
    prior, rank = previous(d, old, prior_x)
    nets = sessions(d)
    chosen = m["chosen"]
    weights = chosen["weights"]
    va = IntervalMap.load(m["ivap"])
    use_va = chosen["method"] == "Venn-Abers"
    nn = nn_input(x, m["gpu"]["columns"])
    maps = {k: load_map(v) for k, v in m["maps"].items()}

    def run(i):
        return prediction(nets, x[i], weights, maps, va, use_va, nn[i], m["ivap_decimals"])

    p, lo, hi = run(slice(None))
    width = hi - lo
    raw = {k: native(tree["model"], x) for k, tree in entries.items()}
    if weights[2]:
        logits = nets["tabresnet"].run(None, {"features": nn})[0].ravel().astype(float)
        raw["tabresnet"] = np.exp(-np.logaddexp(0.0, -logits))
    if use_va:
        combined = mix(raw, weights)
        low, high = va.bounds(combined if ieee else np.round(combined, m["ivap_decimals"]))
        expected = high / (1 - low + high)
    else:
        expected = mix({k: maps[k].predict(r) for k, r in raw.items()}, weights)
    error = float(np.abs(p - expected).max())
    measures = []
    for i in range(1000):
        started = perf_counter_ns()
        run(slice(i, i + 1))
        measures.append((perf_counter_ns() - started) / 1e6)
    p95 = float(np.percentile(measures, 95))
    points = {
        "Always-Approve": np.zeros(len(y)),
        "Logistic": logit["cal"].predict(raw_logistic),
        "v1.2": prior,
        "v2.0": p,
    }
    scores = {**points, "Logistic": raw_logistic, "v1.2": rank}
    acts = {k: evaluate_batch(r, a)[0] for k, r in points.items()}
    acts["v2.0"] = decisions(p, a, width, chosen["delta"])
    if ieee:
        np.savez(REPLAY, time=t, prob=p)
        np.savez(WORK / "serving_samples.npz", test=x)
        write_reference(BUNDLE, x)
        for family, k in base.ROLES.items():
            np.savez(WORK / f"{family}.npz", raw=raw[k])
    np.savez(WORK / f"{d}.paired.npz", old=acts["v1.2"], new=acts["v2.0"], label=y, amount=a, ts=t, p0=lo, p1=hi)
    trial = MSPRT()
    for prev, new, label, usd in zip(acts["v1.2"], acts["v2.0"], y, a, strict=True):
        trial.update(str(prev), str(new), int(label), float(usd))
    models = {}
    intervals = base.intervals(y, scores, base.CONFIG["bootstrap_resamples"])
    for name, r in scores.items():
        metric = base.assess(y, points[name], a, actions=acts[name])
        models[name] = dict(
            **metric,
            **intervals[name],
            ap=float(average_precision_score(y, r)),
            precision100=base.precision_at(y, r, cards),
            bias=metric["slices"][-1]["bias"],
        )
    candidate = models["v2.0"]
    baseline = models["v1.2"]
    checks = base.promotion({**models, "LightGBM": candidate}, error < 1e-5 and p95 < 0.5, base.policy_parity())[
        "checks"
    ]
    checks["slices"] = all(r["ok"] for r in candidate["slices"])
    verdict = trial.result()
    promote = (
        all(checks.values())
        and candidate["loss"] < baseline["loss"]
        and abs(candidate["bias"] - 1) < abs(baseline["bias"] - 1)
        and verdict.verdict == "PROMOTE_READY"
    )
    result = dict(
        n=len(y),
        positives=int(y.sum()),
        winner=chosen["name"],
        models=models,
        checks=checks,
        promotion_status="PROMOTE_CHAMPION" if promote else "HOLD_MODEL_PROMOTION",
        max_abs_diff=error,
        inference_p95_ms=p95,
        msprt=asdict(verdict),
        width_quantiles=np.percentile(width, [50, 95, 99]).tolist(),
        width_mean=float(width.mean()),
        escalations=int(np.sum(acts["v2.0"] != evaluate_batch(p, a)[0])),
        **(proof if ieee else {}),
    )
    print(d, result["winner"], result["promotion_status"], error, p95, result["msprt"], flush=True)
    return result


def score(expected):
    from ml.src.pack_serving import pack_v20

    selections = verify(expected)
    if RECEIPT.exists() or RESULT.exists():
        raise FileExistsError("Score already started")
    policy, prior = joblib.load(base.LOCK)
    if policy != base.fingerprint():
        raise ValueError("Prior policy drift")
    trees = joblib.load(TREES)
    proof = pack_v20(expected, selections["ieee-cis"], trees["ieee-cis"])
    with RECEIPT.open("x", encoding="utf-8") as stream:
        stream.write(expected)
    results = {d: evaluate(d, m, trees[d], prior[d], proof) for d, m in selections.items()}
    base.save_json(RESULT, {"holdout": results, "lock_sha256": expected, "replay_sha256": digest(REPLAY)})
    for folder in (BUNDLE, BUNDLE / "runtime"):
        path = folder / "metadata.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["promotion_status"] = results["ieee-cis"]["promotion_status"]
        meta["release_v20"]["checks"] = results["ieee-cis"]["checks"]
        base.save_json(path, meta)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    phases.add_parser("trees")
    phases.add_parser("lock")
    phases.add_parser("score").add_argument("digest")
    args = parser.parse_args()
    if args.phase == "trees":
        train_trees()
    elif args.phase == "lock":
        lock()
    else:
        score(args.digest)
