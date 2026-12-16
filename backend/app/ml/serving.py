"""Validated, process-local ONNX sessions. Only load trusted deployment bundles."""

import json
from hashlib import sha256
from pathlib import Path

import joblib  # type: ignore[import-untyped]
import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]

from backend.app.ml.portable import IntervalMap, NeuralPath, SliceMap, SmoothMap, calibrated, load_map
from shared.feature_spec import SCHEMA_HASH, load_feature_spec

ROLES = ("champion", "challenger")


BRANCHES = (*ROLES, "tabresnet")


def weights_of(config):
    if "weights" in config:
        return tuple(config["weights"])
    w = config["w"]
    return (w, 1 - w, 0.0)


def ensemble_scores(sessions, rows, weights, maps, *, neural_rows=None, amount=None):
    result = np.zeros(len(rows))
    if amount is None:
        amount = rows[:, 0]
    for key, w in zip(BRANCHES, weights, strict=True):
        if not w:
            continue
        neural = key == "tabresnet"
        features = neural_rows if neural and neural_rows is not None else rows
        raw = sessions[key].run(None, {"features": features})[0][:, 0 if neural else 1].astype(float)
        if not np.isfinite(raw).all() or (not neural and not np.all((raw >= 0) & (raw <= 1))):
            raise ValueError("Invalid ensemble output")
        result += w * calibrated(maps[key], raw, amount, neural)
    if not np.all((result >= 0) & (result <= 1 + 1e-12)):
        raise ValueError("Invalid calibration")
    return np.minimum(result, 1.0)


def prediction(nets, rows, weights, maps, intervals, use_va, neural_rows=None, decimals=None, curve=None, sliced=False):
    """Read each active graph once. IVAP is fitted on uncalibrated mixture scores."""
    raw_mix = np.zeros(len(rows))
    point = np.zeros(len(rows))
    for key, w in zip(BRANCHES, weights, strict=True):
        if not w:
            continue
        neural = key == "tabresnet"
        matrix = neural_rows if neural and neural_rows is not None else rows
        output = nets[key].run(None, {"features": matrix})[0][:, 0 if neural else 1].astype(float)
        raw = np.exp(-np.logaddexp(0.0, -output)) if neural else output
        if not np.all((raw >= 0) & (raw <= 1)):
            raise ValueError("Invalid base probability")
        raw_mix += w * raw
        if not use_va and curve is None:
            point += w * maps[key].predict(raw)
    lo, hi = intervals.bounds(raw_mix if decimals is None else np.round(raw_mix, decimals))
    if curve is not None and not use_va:
        point = curve.predict(raw_mix, rows[:, 0], sliced)
    p = hi / (1 - lo + hi) if use_va else np.minimum(point, 1.0)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid mixture probability")
    return p, lo, hi


class Estimate(float):
    """Numeric probability carrying the interval from this request only."""

    lower: float
    upper: float


class SchemaMismatch(ValueError):
    pass


LEGACY_HASH = "fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07"
LEGACY_METADATA = "6de2b7ad54c96506d5ef492f1502c084a67a1d296d6b6cdbdbf3f7edde451c7b"


class FeatureProjectionAdapter:
    """The source is always a validated v2 snapshot. Only these two target schemas exist."""

    def __init__(self, schema_hash, names):
        source = load_feature_spec().contract["x-model-feature-order"]
        target = {SCHEMA_HASH: source, LEGACY_HASH: source[:12]}.get(schema_hash)
        if target is None or names != target:
            raise SchemaMismatch("Unrecognized feature order or hash")
        self.indices = [source.index(name) for name in names]

    def project(self, rows):
        if rows.ndim != 2 or rows.shape[1] != 16 or not np.isfinite(rows).all():
            raise SchemaMismatch("Incomplete snapshot")
        return rows if len(self.indices) == 16 else np.ascontiguousarray(rows[:, self.indices])


class Registry:
    def __init__(self, directory: Path):
        self.meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        schema = self.meta.get("schema_hash")
        self.order = self.meta.get("feature_order")
        self.adapter = FeatureProjectionAdapter(schema, self.order)
        legacy = schema == LEGACY_HASH
        if legacy and sha256((directory / "metadata.json").read_bytes()).hexdigest() != LEGACY_METADATA:
            raise SchemaMismatch("Unverified legacy bundle")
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
                props.get("schema_hash") != schema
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
        self.baseline_uri = self.uris["champion"]
        self.calibrators = joblib.load(directory / "calibrator.joblib")
        self.ensemble = self.meta.get("blend_v12" if legacy else "blend_v20")
        self.maps: dict = {}
        self.intervals = None
        self.curve = None
        self.sliced = False
        if self.ensemble is not None:
            config = self.ensemble
            weights = weights_of(config)
            graphs = self.uris.copy()
            if len(weights) != 3 or not all(0 <= w <= 1 for w in weights) or abs(sum(weights) - 1) > 1e-12:
                raise ValueError("Invalid simplex")
            if weights[2]:
                data = (directory / "tabresnet.onnx").read_bytes()
                graphs["tabresnet"] = "tabresnet.onnx#" + sha256(data).hexdigest()
                net = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])
                props = net.get_modelmeta().custom_metadata_map
                if (
                    props.get("schema_hash") != SCHEMA_HASH
                    or props.get("family") != "TabResNet"
                    or net.get_inputs()[0].shape != [None, len(self.order)]
                    or net.get_outputs()[0].shape != [None, 1]
                ):
                    raise SchemaMismatch
                self.sessions["tabresnet"] = net
            if config["graphs"] != graphs or not config["checks"] or not all(config["checks"].values()):
                raise ValueError("Invalid blend bundle")
            self.maps = {role: load_map(params) for role, params in config["maps"].items()}
            if "ivap" in config:
                self.intervals = IntervalMap.load(config["ivap"])
                self.use_va = config["method"] in ("Venn-Abers", "unweighted_venn_abers")
                if "release_v22" in self.meta:
                    if config["method"] not in ("1D", "Smooth"):
                        raise ValueError("Unsupported logit calibration")
                    self.curve = SmoothMap(**config["smooth"])
                elif "release_v21" in self.meta:
                    if config["method"] not in ("unweighted_1d", "unweighted_2slice", "unweighted_venn_abers"):
                        raise ValueError("Unsupported calibration method")
                    self.curve = SliceMap.load(config["curve"])
                    self.sliced = config["method"] == "unweighted_2slice"
                self.delta = config["delta"]
                if not 0 <= self.delta <= 1:
                    raise ValueError("Invalid escalation width")
            # Bind the serving identity to both graph digests and the calibration lock.
            key = sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
            self.uris["champion"] = "metadata.json#" + key
        shap = joblib.load(directory / "shap_explainer.joblib")
        self.explainers = shap if isinstance(shap, dict) else {"champion": shap}
        if "challenger" not in self.explainers and (directory / "runtime/metadata.json").exists():
            packed = directory / "runtime"
            if (packed / "challenger.onnx").read_bytes() == (directory / "challenger.onnx").read_bytes():
                self.explainers["challenger"] = joblib.load(packed / "shap_explainer.joblib")["challenger"]
        if "tabresnet" in self.sessions:
            self.explainers["tabresnet"] = NeuralPath(self.sessions["tabresnet"], config["background"])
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
        if not fields.keys() >= set(self.order):
            raise SchemaMismatch("Missing feature")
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

    def estimate(self, rows):
        return prediction(
            self.sessions,
            rows,
            weights_of(self.ensemble),
            self.maps,
            self.intervals,
            self.use_va,
            curve=self.curve,
            sliced=self.sliced,
        )

    def primary_scores(self, rows):
        if self.intervals is not None:
            return self.estimate(rows)[0]
        if self.ensemble is not None:
            return ensemble_scores(self.sessions, rows, weights_of(self.ensemble), self.maps)
        raw = self.sessions["champion"].run(None, {"features": rows})[0][:, 1].astype(float)
        return self.calibrators["champion"].predict(raw)

    def predict(self, role, row):
        if role == "champion" and self.ensemble is not None:
            if self.intervals is not None:
                p, lo, hi = self.estimate(row)
                result = Estimate(p[0])
                result.lower, result.upper = float(lo[0]), float(hi[0])
                return result
            return float(self.primary_scores(row)[0])
        return self.single("champion" if role == "baseline" else role, row)

    def single(self, role, row):
        raw = self.sessions[role].run([self.meta["onnx_output_name"]], {self.meta["onnx_input_name"]: row})[0]
        if not np.isfinite(raw).all() or not 0 <= raw[0, 1] <= 1:
            raise ValueError("Invalid raw probability")
        prob = float(self.calibrators[role].predict(raw[:, 1].astype(np.float64))[0])
        if not 0 <= prob <= 1:
            raise ValueError("Invalid calibrated probability")
        return prob

    def contributions(self, role, row):
        if role == "champion" and self.ensemble is not None:
            return sum(
                w * np.ravel(self.explainers[k].shap_values(row))
                for k, w in zip(BRANCHES, weights_of(self.ensemble), strict=True)
                if w
            )
        return np.ravel(self.explainers["champion" if role == "baseline" else role].shap_values(row))

    def reasons(self, role, row, decision):
        if decision == "APPROVE":
            return []
        values = self.contributions(role, row)
        if len(values) != len(self.order) or not np.isfinite(values).all():
            raise ValueError("Invalid explanation")
        return [
            {"feature": self.order[i], "direction": "UP" if values[i] > 0 else "DOWN", "contribution": float(values[i])}
            for i in np.argsort(-abs(values))[:3]
        ]


class ReleaseRegistry:
    """Two independent ensembles. A promotion changes roles, never the source snapshot."""

    def __init__(self, legacy, candidate, incumbent_intervals, promoted):
        if (legacy.meta["schema_hash"], candidate.meta["schema_hash"]) != (LEGACY_HASH, SCHEMA_HASH):
            raise SchemaMismatch
        if legacy.meta["category_maps"] != candidate.meta["category_maps"]:
            raise SchemaMismatch("Incompatible category encodings")
        primary, shadow = (candidate, legacy) if promoted else (legacy, candidate)
        self.members = {"champion": primary, "challenger": shadow}
        self.uris = {k: v.uris["champion"] for k, v in self.members.items()}
        self.explainers = {k: v.explainers["champion"] for k, v in self.members.items()}
        self.baseline_uri = legacy.uris["champion"]
        self.order = candidate.order
        self.vector = candidate.vector
        self.ensemble = primary.ensemble
        self.active_snapshot = None
        self.use_va = False
        self.incumbent_intervals = incumbent_intervals
        self.meta = {
            "schema_hash": SCHEMA_HASH,
            "thresholds": {k: v.meta["thresholds"]["champion"] for k, v in self.members.items()},
            **{
                k + "_family": "v1.2.0-DualONNX" if v is legacy else "v2.2.0-" + v.meta["release_v22"]["primary"]
                for k, v in self.members.items()
            },
        }

    def predict(self, role, row):
        model = self.members[role]
        rows = model.adapter.project(row)
        if model.meta["schema_hash"] == SCHEMA_HASH:
            return model.predict("champion", rows)
        # A diagnostic IVAP on the frozen point never changes the legacy action.
        point = Estimate(model.predict("champion", rows))
        point.lower, point.upper = self.incumbent_intervals.interval(point)
        return point

    def reasons(self, role, row, decision):
        model = self.members[role]
        return model.reasons("champion", model.adapter.project(row), decision)


def load_registry(directory: Path):
    """Pin both runtime bundles, including calibration and explanation artifacts, before loading."""
    if directory.name != "runtime" or directory.parent.name != "v22":
        # Explicit historical and test bundles still require the live snapshot width.
        standalone = Registry(directory)
        if standalone.meta["schema_hash"] != SCHEMA_HASH or "release_v22" in standalone.meta:
            raise SchemaMismatch("A projected release requires the paired registry")
        return standalone

    manifest = json.loads(Path(__file__).with_name("release.json").read_text(encoding="utf-8"))
    legacy = directory.parents[1] / "v12/runtime"
    for version, bundle in (("v12", legacy), ("v22", directory)):
        for file, expected in manifest["bundles"][version].items():
            if sha256((bundle / file).read_bytes()).hexdigest() != expected:
                raise SchemaMismatch("Unverified release artifact")
    checks = manifest["checks"]
    promote = len(checks) == 7 and all(v is True for v in checks.values()) and manifest["holdout_loss_usd"] < 242039.768
    candidate = Registry(directory)
    info = candidate.meta["release_v22"]
    if info["lock_sha256"] != manifest["selection_sha256"] or manifest["promotion_status"] != (
        "PROMOTED" if promote else "HOLD_MODEL_PROMOTION"
    ):
        raise SchemaMismatch("Inconsistent release verdict")
    return ReleaseRegistry(Registry(legacy), candidate, IntervalMap.load(info["legacy_ivap"]), promote)
