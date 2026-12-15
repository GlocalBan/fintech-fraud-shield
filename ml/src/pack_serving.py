"""Pack trusted WAVE_03 assets without scikit-learn or training libraries in the API image."""

import shutil
import tempfile
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import numpy as np
import shap  # type: ignore[import-untyped]

from backend.app.ml.portable import Isotonic, ProbabilityMap, TreeShap
from backend.app.ml.serving import ROLES, Registry
from shared.feature_spec import ROOT


def pack():
    source = ROOT / "ml/artifacts"
    processed = ROOT / "ml/data/processed"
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
        lean: Isotonic | ProbabilityMap
        if cal.name == "isotonic":
            lean = Isotonic(cal.model.X_thresholds_, cal.model.y_thresholds_, native.meta["isotonic_max_slope"])
        elif cal.name == "sigmoid":
            lean = ProbabilityMap(float(cal.model.coef_[0, 0]), float(cal.model.intercept_[0]))
        elif cal.name == "raw":
            lean = ProbabilityMap()
        else:
            raise ValueError("Unsupported calibrator")
        grid = np.linspace(0, 1, 10001)
        np.testing.assert_allclose(lean.predict(grid), cal.predict(grid), atol=1e-12, rtol=0)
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
