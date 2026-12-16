import ast
from time import perf_counter_ns

import numpy as np
import pytest

from shared.feature_spec import ROOT


def test_smooth_amount():
    from backend.app.ml.portable import SmoothMap
    from ml.src.evaluate_v2_2 import smooth

    score = np.tile([-3.0, -2.0, -1.0, 1.0, 3.0], 100)
    raw = 1 / (1 + np.exp(-score))
    amount = np.linspace(0, 8000, len(score))
    y = np.tile([0, 0, 1, 0, 1], 100)
    for split in ("holdout", "train"):
        with pytest.raises(ValueError):
            smooth(raw, y, amount, split=split)
    with pytest.raises(ValueError):
        smooth(raw, y, -amount, split="validation")
    with pytest.raises(ValueError):
        SmoothMap((1, float("nan"), 0), 0.0)
    with pytest.raises(ValueError):
        smooth(score, y, amount, split="validation")
    m = smooth(raw, y, amount, split="validation")
    assert m.log_amt_center == pytest.approx(np.log1p(np.minimum(amount, 5000.0)).mean())
    assert m == smooth(raw, y, amount, split="matured")
    a, b, c = m.beta
    expected = 1 / (1 + np.exp(-a - b * score - c * (np.log1p(np.minimum(amount, 5000.0)) - m.log_amt_center)))
    values = [m.scalar(float(s), float(v)) for s, v in zip(score, amount, strict=True)]
    assert max(abs(values - expected)) < 1e-6
    assert max(abs(m.predict(raw, amount) - expected)) < 1e-6
    extreme = np.array([0.0, 1.0])
    z = np.log(np.array([1e-6, 1 - 1e-6]) / np.array([1 - 1e-6, 1e-6]))
    np.testing.assert_allclose(
        m.predict(extreme, amount[:2]), [m.scalar(s, v) for s, v in zip(z, amount[:2], strict=True)], atol=1e-12
    )
    assert m.predict(extreme[:1], amount[:1])[0] == pytest.approx(m.scalar(z[0], 0), abs=1e-12)
    assert abs(m.scalar(0, 499.999999) - m.scalar(0, 500.000001)) < 1e-7
    assert m.scalar(1, 5000) == m.scalar(1, 9000)
    start = perf_counter_ns()
    for _ in range(10000):
        m.scalar(1.0, 500.0)
    assert (perf_counter_ns() - start) / 1e10 < 0.01
    for p in (ROOT / "backend/app").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module] if isinstance(node, ast.ImportFrom) else [item.name for item in node.names]
                assert all((n or "").split(".")[0] not in {"sklearn", "scipy"} for n in names)


def test_forward_only():
    from ml.src.evaluate_v2_2 import folds, risk, verdict

    t = np.repeat(np.arange(1000), 2)
    indices = list(folds(t, 50, 1000))
    assert len(indices) == 3
    boundary = 0
    for train, fit, evaluate in indices:
        assert t[train[-1]] + 50 <= t[fit[0]] < t[fit[-1]]
        assert t[fit[-1]] + 50 <= t[evaluate[0]]
        assert t[evaluate[0]] > boundary
        boundary = t[evaluate[-1]]
    for bad in [t[::-1], t + 1]:
        with pytest.raises(ValueError):
            list(folds(bad, 50, 1000))
    assert risk([1, 2, 3]) == pytest.approx(2 + 0.5 * np.sqrt(2 / 3))
    assert verdict([True] * 7, 242039.767) == "PROMOTED"
    for gates, loss in [([True] * 6, 1), ([True] * 6 + [False], 1), ([True] * 7, 242039.768)]:
        assert verdict(gates, loss) == "HOLD_MODEL_PROMOTION"


def test_locked_runtime():
    import json

    from backend.app.ml.serving import Registry
    from ml.src.evaluate_v2_2 import BUNDLE, LOCK, PROOF, verify

    with pytest.raises(ValueError):
        verify("0" * 64)
    evidence = json.loads(PROOF.read_text(encoding="utf-8"))
    m = verify(evidence["lock"])
    assert LOCK.is_file() and len(m["folds"]) == 3
    reg = Registry(BUNDLE / "runtime")
    assert reg.order == m["features"] and len(reg.order) == 16
    assert reg.ensemble["smooth"] == m["smooth"]
    assert reg.curve.log_amt_center == m["smooth"]["log_amt_center"]
    assert evidence["tree_error"] < 1e-5 and evidence["attribution_error"] < 1e-5
    assert evidence["max_abs_diff"] < 1e-5 and evidence["calibration_p95_ms"] < 0.01
    for fold in m["folds"]:
        tr, cal, check = fold["windows"]
        assert tr[1] + 259200 < cal[0] and cal[1] + 259200 < check[0]
        assert check[1] + 259200 < m["test_start"] and fold["neural_parity"] < 1e-5
    assert reg.contributions("champion", np.ones((1, 16), dtype=np.float32)).shape == (16,)
