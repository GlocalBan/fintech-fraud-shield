"""The v2.1 selection is fitted on development data only."""

import json

import numpy as np
import pytest


def test_bounded_weights_are_train_only():
    from ml.src.evaluate_v2_1 import GAMMAS, amount_weights

    assert GAMMAS == (0, 0.25, 0.5, 0.75, 1, 1.5)
    a = np.array([0, 1, 50, 500, 5000, 50000])
    for gamma in GAMMAS:
        weights = amount_weights(a, gamma, split="train")
        expected = 1 + gamma * np.log1p(np.minimum(a, 5000))
        np.testing.assert_allclose(weights, expected / expected.mean(), rtol=1e-12)
        assert weights.mean() == pytest.approx(1, abs=1e-12)
        assert np.all(np.diff(weights) >= 0) and weights[-1] == weights[-2]
    for bad in ([-1], [np.inf], [np.nan], []):
        with pytest.raises(ValueError):
            amount_weights(bad, 1, split="train")
    with pytest.raises(ValueError):
        amount_weights(a, 1, split="validation")


def test_unweighted_prevalence_and_slice():
    from ml.src.evaluate_v2_1 import calibrate

    a = np.repeat([499.99, 500.0], 1000)
    target = np.r_[np.arange(1000) < 20, np.arange(1000) < 120].astype(int)
    inflated = np.full(len(a), 0.42)
    with pytest.raises(ValueError):
        calibrate(inflated, target, a, split="holdout")
    curve = calibrate(inflated, target, a, split="validation")
    for sliced in (False, True):
        prediction = curve.predict(inflated, a, sliced)
        assert prediction.mean() == pytest.approx(target.mean(), abs=1e-9)
        assert abs(prediction[-1] - 0.12) < abs(inflated[-1] - 0.12)
        assert curve.scalar(0.42, 500, sliced) == pytest.approx(prediction[-1], abs=1e-12)
    assert 0.02 < curve.scalar(0.42, 499.99, True) < 0.07 < curve.scalar(0.42, 500, True) < 0.12


def test_locked_validation_export():
    import onnx

    from ml.src.evaluate_v1_2 import digest
    from ml.src.evaluate_v2_1 import LOCK, PROOF, graph, verify

    with pytest.raises(ValueError):
        verify("0" * 64)
    selection = verify(digest(LOCK))
    assert len(selection["grid"]) == 90
    assert selection["fit_end"] + 259200 < selection["check_start"] < selection["test_start"]
    for role in ("champion", "challenger"):
        assert not any(n.op_type == "ZipMap" for n in onnx.load(graph(role)).graph.node)
    proof = json.loads(PROOF.read_text(encoding="utf-8"))
    assert proof["lock"] == digest(LOCK)
    assert proof["rows"] == 1000
    assert proof["max_abs_diff"] < 1e-5 and proof["attribution_error"] < 1e-5
    assert proof["inference_p95_ms"] < 1 and proof["calibration_p95_ms"] < 0.05
