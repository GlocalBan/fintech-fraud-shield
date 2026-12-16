import json
from time import perf_counter_ns

import joblib
import numpy as np
import onnxruntime as ort
import pytest

from ml.src.evaluate_v2_0 import BUNDLE
from ml.src.evaluate_v2_0 import WORK as DATA
from ml.src.export_onnx import explain_top3, verify_metadata
from shared.feature_spec import SCHEMA_HASH, load_feature_spec


@pytest.fixture(scope="module")
def bundle():
    meta = json.loads((BUNDLE / "metadata.json").read_text(encoding="utf-8"))
    verify_metadata(meta)
    assert meta["feature_order"] == load_feature_spec().contract["x-model-feature-order"]
    assert meta["schema_hash"] == SCHEMA_HASH
    assert meta["calibration_stage"] == "post_onnx"
    assert meta["champion_family"] != meta["challenger_family"]
    assert 0 < meta["threshold_review"] < meta["threshold_block"] < 1
    with np.load(DATA / "serving_samples.npz") as data:
        test = data["test"]
    assert len(test) >= 1000
    return meta, test[np.linspace(0, len(test) - 1, 1000, dtype=int)]


def test_validation_thresholds(bundle):
    meta, _ = bundle
    runs = json.loads((DATA.parent / "benchmark.json").read_text(encoding="utf-8"))["results"]
    keys = ("threshold_review", "threshold_block")
    for role in ("champion", "challenger"):
        run = next(r for r in runs if r["dataset"] == "ieee-cis" and r["arm"] == meta[role + "_arm"])
        assert meta["thresholds"][role] == {k: run[k] for k in keys}
    assert {k: meta[k] for k in keys} == meta["thresholds"]["champion"]


def test_reject_drift(bundle):
    meta, _ = bundle
    with pytest.raises(ValueError):
        verify_metadata({**meta, "schema_hash": "0" * 64})
    with pytest.raises(ValueError):
        verify_metadata({**meta, "feature_order": meta["feature_order"][::-1]})


@pytest.mark.parametrize("role", ["champion", "challenger"])
def test_tensor_parity(role, bundle):
    meta, x = bundle
    native, legacy = joblib.load(DATA / (meta[role + "_arm"] + ".joblib"))
    expected = native.predict_proba(x)[:, 1].astype(float)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    path = BUNDLE / (role + ".onnx")
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    (input_,) = session.get_inputs()
    (output,) = session.get_outputs()
    assert input_.name == meta["onnx_input_name"] == "features"
    assert input_.type == "tensor(float)" and input_.shape == [None, len(meta["feature_order"])]
    assert session.get_modelmeta().custom_metadata_map["schema_hash"] == SCHEMA_HASH
    assert output.name == meta["onnx_output_name"]
    (raw,) = session.run(None, {"features": x})
    assert isinstance(raw, np.ndarray) and raw.dtype == np.float32 and raw.shape == (1000, 2)
    assert np.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1).all()
    np.testing.assert_allclose(raw.sum(axis=1), 1, atol=1e-6, rtol=0)
    post = joblib.load(BUNDLE / "calibrator.joblib")[role]
    diff = np.abs(raw[:, 1] - expected).max()
    assert post.name == meta["calibrators"][role]
    assert np.abs(legacy.predict(expected) - legacy.predict(raw[:, 1].astype(float))).max() < 1e-5
    packed = joblib.load(BUNDLE / "runtime/calibrator.joblib")[role]
    calibrated = np.abs(post.predict(expected) - packed.predict(raw[:, 1].astype(float))).max()
    durations = []
    for row in x[:100]:
        start = perf_counter_ns()
        session.run(None, {"features": row[None, :]})
        durations.append((perf_counter_ns() - start) / 1e6)
    print(
        f"{role} bytes={path.stat().st_size} raw={diff:.12g} calibrated={calibrated:.12g} ORT_p95_ms={np.percentile(durations, 95):.6f}"
    )
    assert diff < 1e-5
    assert calibrated < 1e-5


def test_selective_shap(bundle):
    meta, x = bundle
    path = BUNDLE / "shap_explainer.joblib"
    assert path.stat().st_size < 15_000_000
    explainer = joblib.load(path)
    assert len(explainer.data) <= 100
    assert explain_top3(explainer, x[:1], meta, "APPROVE") == []
    times = []
    for row in x[:100]:
        start = perf_counter_ns()
        top = explain_top3(explainer, row[None, :], meta, "REVIEW")
        times.append((perf_counter_ns() - start) / 1e6)
        assert len(top) == 3 and len({key for key, value in top}) == 3
        assert all(key in meta["feature_order"] and np.isfinite(value) for key, value in top)
    expected = np.asarray(explainer.shap_values(x[:1])).reshape(-1)
    want = [(meta["feature_order"][i], expected[i]) for i in np.argsort(-np.abs(expected))[:3]]
    assert explain_top3(explainer, x[:1], meta, "BLOCK") == want
    p95 = np.percentile(times, 95)
    print(f"SHAP bytes={path.stat().st_size} background={len(explainer.data)} p95_ms={p95:.6f}")
    assert p95 < 15


@pytest.mark.parametrize("role", ["champion", "challenger"])
def test_full_holdout_calibration(role, bundle):
    meta, _ = bundle
    with np.load(DATA / "serving_samples.npz") as samples:
        x = samples["test"]
    with np.load(DATA / (meta[role + "_arm"] + ".npz")) as predictions:
        expected = predictions["raw"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(BUNDLE / (role + ".onnx")), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    raw = session.run(None, {"features": x})[0][:, 1].astype(float)
    post = joblib.load(BUNDLE / "calibrator.joblib")[role]
    diff = np.abs(raw - expected).max()
    calibrated = np.abs(post.predict(raw) - post.predict(expected)).max()
    print(f"{role} all={len(x)} raw={diff:.12g} calibrated={calibrated:.12g}")
    assert diff < 1e-5
    assert calibrated < 1e-5
