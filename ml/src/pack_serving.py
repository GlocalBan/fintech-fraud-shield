"""Pack trusted WAVE_03 assets without scikit-learn or training libraries in the API image."""

import json
import shutil
import tempfile
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import numpy as np
import shap  # type: ignore[import-untyped]

from backend.app.ml.portable import Isotonic, ProbabilityMap, TreeShap
from backend.app.ml.serving import ROLES, Registry
from shared.feature_spec import ROOT


def portable_calibration(cal, gain=10):
    lean: Isotonic | ProbabilityMap
    if cal.name == "isotonic":
        lean = Isotonic(cal.model.X_thresholds_, cal.model.y_thresholds_, gain)
    elif cal.name == "sigmoid":
        lean = ProbabilityMap(float(cal.model.coef_[0, 0]), float(cal.model.intercept_[0]))
    elif cal.name == "raw":
        lean = ProbabilityMap()
    else:
        raise ValueError("Unsupported calibrator")
    grid = np.linspace(0, 1, 10001)
    np.testing.assert_allclose(lean.predict(grid), cal.predict(grid), atol=1e-12, rtol=0)
    return lean


def prepare_v12(source):
    from ml.src.evaluate_v1_2 import RECEIPT, REPLAY, RESULT, base, digest, promote, verify

    report = json.loads(RESULT.read_text(encoding="utf-8"))
    locked = report["lock_sha256"]
    if RECEIPT.read_text(encoding="utf-8") != locked or digest(REPLAY) != report["replay_sha256"]:
        raise ValueError("Invalid evaluation evidence")
    selection = verify(locked)["ieee-cis"]
    primary = report["holdout"]["ieee-cis"]
    models = primary["models"]
    candidates = {m["name"]: m for m in selection["finalists"]}
    winner = promote(models["rc1"], [models[name] for name in candidates])
    if winner["name"] != primary["winner"] or primary["activate_blend"] != (winner is not models["rc1"]):
        raise ValueError("Inconsistent winner")
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    meta.pop("blend_v12", None)
    family = "LightGBM"
    if primary["activate_blend"]:
        chosen = candidates[winner["name"]]
        family = chosen["architecture"]
        graphs = {k: selection["graphs"][k] for k in chosen["maps"]}
        meta["blend_v12"] = {
            "weights": chosen["weights"],
            "maps": chosen["maps"],
            "graphs": graphs,
            "checks": winner["checks"],
            "lock_sha256": locked,
            "background": selection["background"],
        }
    meta["release_v12"] = {"primary": family, "metrics": winner, "lock_sha256": locked, "gpu": selection["gpu"]}
    base.save_json(source / "metadata.json", meta)


def tree_kernel(exp):
    model = exp.model
    state = TreeShap(
        (
            model.children_left,
            model.children_right,
            model.children_default,
            model.features,
            model.thresholds,
            model.threshold_types,
            model.values,
            model.node_sample_weight,
            model.max_depth,
        ),
        exp.data,
        model.base_offset,
    )
    return state


def pack():
    source = ROOT / "ml/artifacts"
    processed = ROOT / "ml/data/processed"
    from ml.src.evaluate_policy_v1_1 import partition

    prepare_v12(source)
    native = Registry(source)
    x, _, _, _, _, val, _ = partition("ieee-cis", holdout=False)
    rows = x[val[:1000]]
    champion = native.explainers["champion"]
    other, _ = joblib.load(processed / (native.meta["challenger_arm"] + ".joblib"))
    native.explainers["challenger"] = shap.TreeExplainer(
        other, data=champion.data, feature_perturbation="interventional"
    )
    calibrators = {}
    explainers = {}
    for role in ROLES:
        cal = native.calibrators[role]
        lean = portable_calibration(cal, native.meta["isotonic_max_slope"])
        calibrators[role] = lean
        exp = native.explainers[role]
        state = tree_kernel(exp)
        np.testing.assert_allclose(state.shap_values(rows[:16]), exp.shap_values(rows[:16]), atol=1e-7, rtol=0)
        explainers[role] = state
    target = source / "runtime"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as temp:
        stage = Path(temp)
        for name in ["metadata.json", "champion.onnx", "challenger.onnx"]:
            shutil.copyfile(source / name, stage / name)
        if "tabresnet" in native.sessions:
            shutil.copyfile(source / "tabresnet.onnx", stage / "tabresnet.onnx")
        joblib.dump(calibrators, stage / "calibrator.joblib")
        joblib.dump(explainers, stage / "shap_explainer.joblib", compress=3)
        packed = Registry(stage)
        for role in ROLES:
            scores = packed.sessions[role].run(None, {"features": rows})[0][:, 1].astype(float)
            np.testing.assert_allclose(
                packed.calibrators[role].predict(scores), native.calibrators[role].predict(scores), atol=1e-12, rtol=0
            )
            print(role, "1000 calibration and 16 TreeSHAP comparisons passed")
        np.testing.assert_allclose(packed.primary_scores(rows), native.primary_scores(rows), atol=1e-12, rtol=0)
        error = max(
            float(
                np.max(abs(packed.contributions("champion", r[None, :]) - native.contributions("champion", r[None, :])))
            )
            for r in rows[:32]
        )
        if not error < 1e-5:
            raise ValueError("Composite attribution parity failed")
        print("composite max_abs_diff", error, packed.meta["release_v12"]["primary"], packed.uris["champion"])
        for path in stage.iterdir():
            shutil.copyfile(path, target / path.name)


if __name__ == "__main__":
    pack()


def pack_v20(expected, selection, trees):
    from ml.src.evaluate_v2_0 import BUNDLE, WORK, graph

    return _pack_trees(expected, selection, trees, BUNDLE, WORK, lambda key: graph("ieee-cis", key))


def pack_v21(expected):
    from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]

    from ml.src.calibrate_and_policy import Calibration
    from ml.src.evaluate_v2_1 import BUNDLE, WORK, D, graph, prior, read_trees, verify

    selection = verify(expected)
    x, y, _, _, _, val, _, _ = prior.windows(D)
    entries = {}
    for key, model in read_trees(selection["chosen"]["gamma"]).items():
        # Standalone roles use independent unweighted calibrators. The primary
        # prediction uses the locked map fitted to the raw mixture.
        iso = IsotonicRegression(out_of_bounds="clip").fit(prior.native(model, x[val]), y[val])
        entries[key] = {"model": model, "cal": Calibration("isotonic", iso)}
    return _pack_trees(expected, selection, entries, BUNDLE, WORK, graph)


def pack_v22(expected, selection):
    from ml.src.calibrate_and_policy import Calibration
    from ml.src.evaluate_v2_2 import BUNDLE, TREES, WORK, graph

    # Single graph probabilities are raw. Only the joined ensemble is recalibrated.
    entries = {
        role: {"model": tree, "cal": Calibration("raw", None)} for role, tree in joblib.load(TREES)["models"].items()
    }
    return _pack_trees(expected, selection, entries, BUNDLE, WORK, graph)


def neural_reference(session, row, background):
    """Independent scalar walk over each of the two opposite feature permutations."""
    total = np.zeros(row.shape[1])
    for order in (range(len(total)), reversed(range(len(total)))):
        v = np.asarray([background], dtype=np.float32)
        prev = float(session.run(None, {"features": v})[0][0, 0])
        for i in order:
            v[0, i] = row[0, i]
            current = float(session.run(None, {"features": v})[0][0, 0])
            total[i] += (current - prev) / 2
            prev = current
    return total


def _pack_trees(expected, selection, trees, bundle, work, graph_path):
    """Stage the selected candidate separately from the v1.2 production bundle."""
    from time import perf_counter_ns

    from ml.src.evaluate_v2_0 import ENCODERS, base, windows
    from ml.src.train_benchmark import feature_order
    from shared.feature_spec import SCHEMA_HASH

    data = "ieee-cis"
    runtime = bundle / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    x, _, _, _, train, val, _, _ = windows(data)
    rows = x[val[:1000]]
    chosen = selection["chosen"]
    weights = chosen["weights"]
    thresholds = {
        k: dict(zip(("threshold_review", "threshold_block"), v["thresholds"], strict=True))
        for family, v in joblib.load(base.LOCK)[1][data].items()
        if (k := base.ROLES.get(family))
    }
    config = {
        "weights": weights,
        "maps": selection.get("maps", {}),
        "ivap": selection["ivap"],
        "method": chosen["method"],
        "delta": chosen["delta"],
        "lock_sha256": expected,
        "background": selection["background"],
        "graphs": {k: k + ".onnx#" + h for k, h in selection["graphs"].items() if k != "tabresnet" or weights[2]},
        "checks": {"schema": True, "validation_selection": True},
    }
    meta = dict(
        schema_hash=SCHEMA_HASH,
        feature_order=feature_order(),
        calibration_stage="post_onnx",
        thresholds=thresholds,
        **thresholds["champion"],
        category_maps=json.loads(ENCODERS.read_text(encoding="utf-8")),
        imputation_defaults={"ProductCD": -1, "P_emaildomain": -1, "addr1": -1},
        onnx_input_name="features",
        onnx_output_name="probabilities",
        policy_version="1.1",
        promotion_status="HOLD_MODEL_PROMOTION",
        champion_family="LightGBM",
        challenger_family="XGBoost",
        champion_arm="LightGBM",
        challenger_arm="XGBoost",
        calibrators={k: v["cal"].name for k, v in trees.items()},
        blend_v20=config,
        release_v20={
            "primary": chosen["architecture"],
            "lock_sha256": expected,
            "name": chosen.get("name", chosen["architecture"] + "-" + chosen["method"]),
            "gpu": selection.get("gpu"),
        },
    )
    if "curve" in selection:
        config["curve"] = selection["curve"]
        meta["release_v21"] = {**meta.pop("release_v20"), "gamma": chosen["gamma"]}
    if "smooth" in selection:
        config["smooth"] = selection["smooth"]
        meta["release_v22"] = {**meta.pop("release_v20"), "legacy_ivap": selection["legacy_ivap"]}
    explainers = {}
    lean = {}
    for family, k in base.ROLES.items():
        entry = trees[k]
        joblib.dump((entry["model"], entry["cal"]), work / f"{family}.joblib")
        explainer = shap.TreeExplainer(entry["model"], data=x[train[:8]], feature_perturbation="interventional")
        explainers[k] = tree_kernel(explainer)
        lean[k] = portable_calibration(entry["cal"])
        np.testing.assert_allclose(
            explainers[k].shap_values(rows[:32]), explainer.shap_values(rows[:32]), atol=1e-7, rtol=0
        )
        if k == "champion":
            joblib.dump(explainer, bundle / "shap_explainer.joblib", compress=3)
    for directory in (bundle, runtime):
        base.save_json(directory / "metadata.json", meta)
        for k in config["graphs"]:
            shutil.copyfile(graph_path(k), directory / f"{k}.onnx")
    joblib.dump({k: v["cal"] for k, v in trees.items()}, bundle / "calibrator.joblib")
    joblib.dump(lean, runtime / "calibrator.joblib")
    joblib.dump(explainers, runtime / "shap_explainer.joblib", compress=3)
    source, packed = Registry(bundle), Registry(runtime)
    np.testing.assert_allclose(source.primary_scores(rows), packed.primary_scores(rows), rtol=0, atol=1e-10)
    if "curve" in selection or "smooth" in selection:
        for key, entry in trees.items():
            source.explainers[key] = shap.TreeExplainer(
                entry["model"], data=x[train[:8]], feature_perturbation="interventional"
            )
    times = []
    err = tree_error = 0.0
    for row in rows[:100]:
        v = row[None, :]
        if "smooth" in selection:
            target = sum(weights[i] * source.explainers[k].shap_values(v).ravel() for i, k in enumerate(ROLES))
            kernels = sum(weights[i] * packed.explainers[k].shap_values(v).ravel() for i, k in enumerate(ROLES))
            tree_error = max(tree_error, float(np.abs(kernels - target).max()))
            if weights[2]:
                target += weights[2] * neural_reference(source.sessions["tabresnet"], v, selection["background"])
            if target.shape != (16,) or tree_error >= 1e-5:
                raise ValueError("Contracted TreeSHAP mismatch")
        else:
            target = source.contributions("champion", v)
        start = perf_counter_ns()
        values = packed.contributions("champion", v)
        times.append((perf_counter_ns() - start) / 1e6)
        err = max(err, float(np.abs(target - values).max()))
    if err >= 1e-5:
        raise ValueError("Attribution parity failed")
    print("Validation attribution max_abs_diff", err, "p95", np.percentile(times, 95), flush=True)
    proof = {"attribution_error": err, "attribution_p95_ms": float(np.percentile(times, 95))}
    if "smooth" in selection:
        proof["tree_error"] = tree_error
    return proof
