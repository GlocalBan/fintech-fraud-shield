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
