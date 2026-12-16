"""Export the benchmark's two contract-compatible families for local serving."""

import json
import tempfile
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import numpy as np
import onnx
import shap  # type: ignore[import-untyped]

from ml.src.train_benchmark import DATA, ML, feature_order
from shared.feature_spec import SCHEMA_HASH, load_feature_spec

BUNDLE = ML / "artifacts"


def verify_metadata(meta):
    if meta.get("schema_hash") != SCHEMA_HASH or meta.get("feature_order") != feature_order():
        raise ValueError("Serving schema_hash or feature order mismatch")


def explain_top3(explainer, row, meta, decision):
    if decision not in ("REVIEW", "BLOCK"):
        return []
    contributions = np.asarray(explainer.shap_values(row)).reshape(-1)
    if len(contributions) != len(meta["feature_order"]):
        raise ValueError("Expected a single row of feature contributions")
    return [(meta["feature_order"][i], float(contributions[i])) for i in np.argsort(-np.abs(contributions))[:3]]


def align_float_splits(graph, model):
    """A LEQ threshold must round down on the float32 lattice, even for negative values."""
    node = next(n for n in graph.graph.node if n.op_type == "TreeEnsembleClassifier")
    attrs = {a.name: a for a in node.attribute}
    indices = {
        (t, k): i for i, (t, k) in enumerate(zip(attrs["nodes_treeids"].ints, attrs["nodes_nodeids"].ints, strict=True))
    }
    for tree in model.booster_.dump_model()["tree_info"]:
        stack = [(0, tree["tree_structure"])]
        while stack:
            k, split = stack.pop()
            if "split_index" not in split:
                continue
            i = indices[tree["tree_index"], k]
            if (
                attrs["nodes_modes"].strings[i] != b"BRANCH_LEQ"
                or split["decision_type"] != "<="
                or split["split_feature"] != attrs["nodes_featureids"].ints[i]
            ):
                raise ValueError("Unsupported LightGBM branch")
            threshold = split["threshold"]
            value = np.float32(threshold)
            if float(value) > threshold:
                value = np.nextafter(value, np.float32(-np.inf))
            attrs["nodes_values"].floats[i] = float(value)
            stack.append((attrs["nodes_truenodeids"].ints[i], split["left_child"]))
            stack.append((attrs["nodes_falsenodeids"].ints[i], split["right_child"]))


def convert(model, family, path, meta):
    # Metadata checks and attribution do not need the converter's sklearn operator registry.
    import onnxmltools  # type: ignore[import-untyped]
    from onnxmltools.convert.common.data_types import FloatTensorType  # type: ignore[import-untyped]

    inputs = [("features", FloatTensorType([None, len(meta["feature_order"])]))]
    if family == "LightGBM":
        graph = onnxmltools.convert_lightgbm(model, initial_types=inputs, zipmap=False, target_opset=15)
        align_float_splits(graph, model)
    elif family == "XGBoost":
        # The XGBoost converter always emits tensors and has no ZipMap option.
        graph = onnxmltools.convert_xgboost(model, initial_types=inputs, target_opset=15)
    else:
        model.save_model(str(path), format="onnx")
        graph = onnx.load(str(path))
        nodes = [node for node in graph.graph.node if node.op_type != "ZipMap"]
        del graph.graph.node[:]
        graph.graph.node.extend(nodes)
    proto = graph.graph
    if any(node.op_type == "ZipMap" for node in proto.node):
        raise ValueError("Probability output must be a tensor")
    out = proto.output[1].name
    if family == "CatBoost":
        out = next(n.output[1] for n in proto.node if n.op_type == "TreeEnsembleClassifier")
    if out != "probabilities":
        proto.node.append(onnx.helper.make_node("Identity", [out], ["probabilities"]))
    del proto.output[:]
    proto.output.append(onnx.helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [None, 2]))
    onnx.helper.set_model_props(graph, {"schema_hash": SCHEMA_HASH, "family": family})
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))


def export_locked(arms, stage, meta):
    """Calibration is post-ONNX. Rebuild both tensor graphs from frozen native weights."""
    verify_metadata(meta)
    calibrators = {}
    for role in ("champion", "challenger"):
        family = meta[role + "_family"]
        entry = arms[family]
        convert(entry["model"], family, stage / f"{role}.onnx", meta)
        calibrators[role] = entry["cal"]
    joblib.dump(calibrators, stage / "calibrator.joblib")


def main():
    summary = json.loads((DATA / "benchmark.json").read_text(encoding="utf-8"))
    runs = summary["results"]
    with np.load(DATA / "serving_samples.npz") as sample:
        background = sample["background"][:8]
    meta = {
        "schema_hash": SCHEMA_HASH,
        "feature_order": feature_order(),
        "imputation_defaults": {"P_emaildomain": -1, "addr1": -1, "ProductCD": -1},
        "category_maps": summary["encoders"],
        "onnx_input_name": "features",
        "onnx_output_name": "probabilities",
        "calibration_stage": "post_onnx",
        "isotonic_max_slope": 10,
        "mlflow_run_ids": {e["dataset"] + "/" + e["arm"]: e["run_id"] for e in runs},
        "test_metrics": {},
        "calibrators": {},
        "thresholds": {},
    }
    calibrators = {}
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        for role in ("champion", "challenger"):
            arm = summary[role]
            entry = next(e for e in runs if e["dataset"] == "ieee-cis" and e["arm"] == arm)
            load_feature_spec(entry["schema_hash"])
            model, cal = joblib.load(DATA / f"{arm}.joblib")
            family = arm.split("-")[-1]
            meta[role + "_family"] = family
            meta[role + "_arm"] = arm
            meta["test_metrics"][role] = entry["metrics"]
            meta["calibrators"][role] = cal.name
            meta["thresholds"][role] = {k: entry[k] for k in ("threshold_review", "threshold_block")}
            calibrators[role] = cal
            convert(model, family, stage / f"{role}.onnx", meta)
            if role == "champion":
                meta.update(meta["thresholds"][role])
                explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
                joblib.dump(explainer, stage / "shap_explainer.joblib", compress=3)
        verify_metadata(meta)
        joblib.dump(calibrators, stage / "calibrator.joblib")
        BUNDLE.mkdir(exist_ok=True)
        for artifact in stage.iterdir():
            artifact.replace(BUNDLE / artifact.name)
        (BUNDLE / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
