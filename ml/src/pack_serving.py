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
    from hashlib import sha256

    from ml.src.evaluate_v1_2 import LOCK, RESULT, VALIDATION, base, digest, eligible

    report = json.loads(RESULT.read_text(encoding="utf-8"))
    if digest(LOCK) != report["lock_sha256"]:
        raise ValueError("Selection checksum mismatch")
    previous, validation, locked = joblib.load(LOCK)
    if previous != digest(base.LOCK) or validation != digest(VALIDATION):
        raise ValueError("Validation evidence mismatch")
    primary = report["holdout"]["ieee-cis"]
    rc, blend = (primary["models"][k] for k in ("rc1", "blend"))
    chosen = locked["ieee-cis"]
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    meta.pop("blend_v12", None)
    if primary["activate_blend"] and eligible(
        primary["checks"], rc["loss"], rc["slices"][-1]["bias"], blend["loss"], blend["slices"][-1]["bias"]
    ):
        params = {}
        for role, cal in chosen["maps"].items():
            portable = portable_calibration(cal)
            if isinstance(portable, Isotonic):
                params[role] = {
                    "name": "isotonic",
                    "x": portable.x.tolist(),
                    "y": portable.y.tolist(),
                    "gain": portable.gain,
                }
            else:
                params[role] = {"name": "sigmoid", "slope": portable.slope, "intercept": portable.intercept}
        graphs = {role: f"{role}.onnx#" + sha256((source / f"{role}.onnx").read_bytes()).hexdigest() for role in ROLES}
        meta["blend_v12"] = {
            **chosen["choice"],
            "maps": params,
            "graphs": graphs,
            "checks": primary["checks"],
            "lock_sha256": report["lock_sha256"],
        }
    meta["release_v12"] = {
        "primary": "DualONNX" if "blend_v12" in meta else "LightGBM",
        "metrics": blend if "blend_v12" in meta else rc,
        "parity": primary["parity"],
    }
    base.save_json(source / "metadata.json", meta)


def pack():
    source = ROOT / "ml/artifacts"
    processed = ROOT / "ml/data/processed"
    if (processed / "policy_v12.json").exists():
        prepare_v12(source)
    native = Registry(source)
    with np.load(processed / "serving_samples.npz") as samples:
        rows = samples["test"][:1000]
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
    with tempfile.TemporaryDirectory(dir=processed) as temp:
        stage = Path(temp)
        for name in ["metadata.json", "champion.onnx", "challenger.onnx"]:
            shutil.copyfile(source / name, stage / name)
        joblib.dump(calibrators, stage / "calibrator.joblib")
        joblib.dump(explainers, stage / "shap_explainer.joblib", compress=3)
        packed = Registry(stage)
        for role in ROLES:
            scores = packed.sessions[role].run(None, {"features": rows})[0][:, 1].astype(float)
            np.testing.assert_allclose(
                packed.calibrators[role].predict(scores), native.calibrators[role].predict(scores), atol=1e-12, rtol=0
            )
            print(role, "1000 calibration and 16 TreeSHAP comparisons passed")
        for path in stage.iterdir():
            path.replace(target / path.name)


if __name__ == "__main__":
    pack()
