"""Validated, process-local ONNX sessions. Only load trusted deployment bundles."""

import json
from hashlib import sha256
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]

from backend.app.ml.portable import Isotonic, ProbabilityMap
from shared.feature_spec import SCHEMA_HASH, load_feature_spec

ROLES = ("champion", "challenger")


class SchemaMismatch(ValueError):
    pass


class Registry:
    def __init__(self, directory: Path):
        self.meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        self.order = load_feature_spec().contract["x-model-feature-order"]
        if self.meta["schema_hash"] != SCHEMA_HASH or self.meta["feature_order"] != self.order:
            raise SchemaMismatch
        if (
            self.meta["calibration_stage"] != "post_onnx"
            or not 0 < self.meta["threshold_review"] < self.meta["threshold_block"] < 1
            or set(self.meta["category_maps"]) != {"ProductCD", "P_emaildomain"}
            or self.meta["imputation_defaults"] != {"ProductCD": -1, "P_emaildomain": -1, "addr1": -1}
        ):
            raise ValueError("Invalid serving metadata")
        self.active_snapshot = None
        self.sessions = {}
        self.uris = {}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        for role in ROLES:
            data = (directory / f"{role}.onnx").read_bytes()
            session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
            (inp,) = session.get_inputs()
            (out,) = session.get_outputs()
            props = session.get_modelmeta().custom_metadata_map
            if (
                props.get("schema_hash") != SCHEMA_HASH
                or props.get("family") != self.meta[role + "_family"]
                or inp.name != self.meta["onnx_input_name"]
                or inp.type != "tensor(float)"
                or inp.shape != [None, len(self.order)]
                or out.name != self.meta["onnx_output_name"]
                or out.type != "tensor(float)"
                or out.shape != [None, 2]
            ):
                raise SchemaMismatch
            self.sessions[role] = session
            self.uris[role] = f"{role}.onnx#{sha256(data).hexdigest()}"
        self.calibrators = joblib.load(directory / "calibrator.joblib")
        self.ensemble = self.meta.get("blend_v12")
        self.maps: dict[str, Isotonic | ProbabilityMap] = {}
        if self.ensemble is not None:
            config = self.ensemble
            if config["graphs"] != self.uris or not 0 <= config["w"] <= 1 or not all(config["checks"].values()):
                raise ValueError("Invalid blend bundle")
            for role in ROLES:
                params = config["maps"][role]
                if params["name"] == "sigmoid":
                    self.maps[role] = ProbabilityMap(params["slope"], params["intercept"])
                elif params["name"] == "isotonic":
                    self.maps[role] = Isotonic(np.asarray(params["x"]), np.asarray(params["y"]), params["gain"])
                else:
                    raise ValueError("Unsupported blend calibrator")
            # A deployment with the old registry must explicitly enroll the new model identity.
            key = sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
            self.uris["champion"] = "metadata.json#" + key
        shap = joblib.load(directory / "shap_explainer.joblib")
        self.explainers = shap if isinstance(shap, dict) else {"champion": shap}
        if "challenger" not in self.explainers and (directory / "runtime/metadata.json").exists():
            packed = directory / "runtime"
            if (packed / "challenger.onnx").read_bytes() == (directory / "challenger.onnx").read_bytes():
                self.explainers["challenger"] = joblib.load(packed / "shap_explainer.joblib")["challenger"]
        for role in ROLES:
            self.predict(role, np.zeros((1, len(self.order)), dtype=np.float32))
        if (
            any(not callable(getattr(e, "shap_values", None)) for e in self.explainers.values())
            or "champion" not in self.explainers
        ):
            raise ValueError("Missing TreeSHAP")

    def vector(self, core, history):
        fields = {**core, **history}
        defaults = self.meta["imputation_defaults"]
        for key, mapping in self.meta["category_maps"].items():
            fields[key] = mapping.get(fields.get(key), defaults[key])
        if fields.get("addr1") is None:
            fields["addr1"] = defaults["addr1"]
        row = np.array([[fields[k] for k in self.order]], dtype=np.float32)
        if not np.isfinite(row).all():
            raise ValueError("Invalid model vector")
        return row

    def blend(self, row, weight, maps):
        if not 0 <= weight <= 1:
            raise ValueError("Invalid blend weight")
        p = []
        for role in ROLES:
            raw = self.sessions[role].run([self.meta["onnx_output_name"]], {self.meta["onnx_input_name"]: row})[0][:, 1]
            if not np.all((raw >= 0) & (raw <= 1)):
                raise ValueError("Invalid ONNX probability")
            calibrated = maps[role].predict(raw.astype(float))
            if not np.all((calibrated >= 0) & (calibrated <= 1)):
                raise ValueError("Invalid blend calibration")
            p.append(calibrated)
        return weight * p[0] + (1 - weight) * p[1]

    def primary_scores(self, rows):
        if self.ensemble is not None:
            return self.blend(rows, self.ensemble["w"], self.maps)
        raw = self.sessions["champion"].run(None, {"features": rows})[0][:, 1].astype(float)
        return self.calibrators["champion"].predict(raw)

    def predict(self, role, row):
        if role == "champion" and self.ensemble is not None:
            return float(self.primary_scores(row)[0])
        return self.single(role, row)

    def single(self, role, row):
        raw = self.sessions[role].run([self.meta["onnx_output_name"]], {self.meta["onnx_input_name"]: row})[0]
        if not np.isfinite(raw).all() or not 0 <= raw[0, 1] <= 1:
            raise ValueError("Invalid raw probability")
        prob = float(self.calibrators[role].predict(raw[:, 1].astype(np.float64))[0])
        if not 0 <= prob <= 1:
            raise ValueError("Invalid calibrated probability")
        return prob

    def reasons(self, role, row, decision):
        if decision == "APPROVE":
            return []
        values = np.ravel(self.explainers[role].shap_values(row))
        if len(values) != len(self.order) or not np.isfinite(values).all():
            raise ValueError("Invalid explanation")
        return [
            {"feature": self.order[i], "direction": "UP" if values[i] > 0 else "DOWN", "contribution": float(values[i])}
            for i in np.argsort(-abs(values))[:3]
        ]
