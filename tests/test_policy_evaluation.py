import numpy as np
import pytest


def test_selection_is_temporal_and_validation_only():
    from ml.src.evaluate_policy_v1_1 import select_calibration

    y = np.tile([0, 1], 100)
    scores = 0.1 + 0.5 * y
    ts = np.arange(200)
    for split in ("test", "holdout", "train"):
        with pytest.raises(ValueError):
            select_calibration(scores, y, np.ones(200), ts, 5, split=split)
    with pytest.raises(ValueError):
        select_calibration(scores, y, np.ones(200), ts[::-1], 5, split="validation")
    cal, report = select_calibration(scores, y, np.ones(200), ts, 5, split="validation")
    assert set(report["candidates"]) == {"raw", "sigmoid", "isotonic"}
    assert report["fit_end"] + 5 <= report["select_start"]
    assert cal.name == report["choice"]
    assert all(len(m["slices"]) == 4 for m in report["candidates"].values())


def test_slice_boundaries_and_realized_loss():
    from ml.src.evaluate_policy_v1_1 import assess

    y = np.array([1, 0, 1, 0])
    report = assess(y, np.array([0.01, 0.3, 0.1, 0.99]), np.array([2.0, 25.0, 100.0, 500.0]))
    assert report["loss"] == pytest.approx(2 + 5 + 24 + 25)
    assert [s["n"] for s in report["slices"]] == [1] * 4
    assert [s["loss"] for s in report["slices"]] == pytest.approx([2, 5, 24, 25])
    assert report["slices"][1]["bias"] is None
    assert report["slices"][2]["bias"] == pytest.approx(0.1)
    assert report["rates"] == [0.25, 0.5, 0.25]
    assert not report["action_ok"]


def test_entities_and_paired_bootstrap():
    from ml.src.evaluate_policy_v1_1 import intervals, precision_at

    y = np.tile([0, 1, 0, 0], 100)
    score = np.tile([0.9, 0.8, 0.7, 0.2], 100)
    ids = np.repeat(np.arange(200), 2)
    assert precision_at(y, score, ids) == 1
    assert precision_at(y, score, None) == 0
    ci = intervals(y, {"Logistic": score, "Twin": score}, 20)
    assert ci["Twin"]["delta"] == [0, 0]


def test_promotion_fails_closed():
    from ml.src.evaluate_policy_v1_1 import promotion

    c = {"loss": 2, "delta": [0.01, 0.02], "action_ok": True, "rates": [0.8, 0.19, 0.01]}
    models = {"LightGBM": c, "Always-Approve": {"loss": 4}, "Logistic": {"loss": 3}}
    assert promotion(models, True, True)["status"] == "PROMOTE_CHAMPION"
    for change in ({"loss": 3}, {"loss": 4}, {"delta": [0, 0.02]}, {"action_ok": False}, {"rates": [0.81, 0.19, 0]}):
        assert promotion({**models, "LightGBM": {**c, **change}}, True, True)["status"] == "HOLD_MODEL_PROMOTION"
    for onnx, policy in [(False, True), (True, False)]:
        assert promotion(models, onnx, policy)["status"] == "HOLD_MODEL_PROMOTION"
