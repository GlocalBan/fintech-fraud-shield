import json
from unittest.mock import Mock

import numpy as np
import pytest

from shared.feature_spec import ROOT


def test_amount_calibration():
    from ml.src.evaluate_v1_2 import fit_amount

    rng = np.random.default_rng(32)
    z = rng.normal(size=500)
    a = rng.uniform(1, 1000, len(z))
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    with pytest.raises(ValueError):
        fit_amount(z, y, a, split="holdout")
    maps = fit_amount(z, y, a, split="validation")
    assert set(maps) == {"unweighted", "log1p", "sqrt"}
    for cal in maps.values():
        b0, b1, b2, b3 = cal.beta
        h = np.log1p(a)
        expected = 1 / (1 + np.exp(-(b0 + b1 * z + b2 * h + b3 * z * h)))
        np.testing.assert_allclose(cal.predict(z, a), expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose([cal.scalar(x, v) for x, v in zip(z, a, strict=True)], expected, atol=1e-12, rtol=0)
        assert min(b1, b1 + b3 * np.log1p(1e6)) > 0
        with pytest.raises(ValueError):
            type(cal)((0, 1, 0, -1))


def test_tabresnet_export(tmp_path):
    # Release CUDA DLLs before the Docker integration suites run on memory-limited hosts.
    from multiprocessing import get_context

    child = get_context("spawn").Process(target=_export_check, args=(tmp_path,))
    child.start()
    try:
        child.join()
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.terminate()
            child.join()
        child.close()


def _export_check(tmp_path):
    import onnx
    import torch

    from ml.src.train_tabresnet_gpu import TabResNet, export

    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    train = rng.normal(size=(2000, 12)).astype(np.float32)
    model = TabResNet(train).eval()
    rows = torch.from_numpy(train[:1000] * 50)
    target = tmp_path / "tabresnet.onnx"
    error = export(model, rows, target)
    assert error < 1e-5 and target.stat().st_size < 500000
    graph = onnx.load(str(target))
    assert graph.opset_import[0].version == 17
    assert {"Clip", "Sub", "Div"} <= {node.op_type for node in graph.graph.node}
    assert all(n.domain in ("", "ai.onnx") for n in graph.graph.node)


@pytest.mark.parametrize("weights", [(0.4, 0.6, 0.0), (0.4, 0.3, 0.3)])
def test_composite(weights):
    from backend.app.ml.serving import Registry

    reg = Registry(ROOT / "ml/artifacts/v20/runtime")
    reg.ensemble = {"weights": weights}
    row = np.arange(16, dtype=np.float32)[None, :]
    terms = [np.roll(row, i, axis=1) for i in range(3)]
    reg.explainers = {k: Mock() for k in ("champion", "challenger", "tabresnet")}
    for exp, term in zip(reg.explainers.values(), terms, strict=True):
        exp.shap_values.return_value = term
    assert reg.reasons("champion", row, "APPROVE") == []
    assert not any(e.shap_values.called for e in reg.explainers.values())
    expected = sum(w * p for w, p in zip(weights, terms, strict=True)).ravel()
    np.testing.assert_allclose(reg.contributions("champion", row), expected, atol=1e-5, rtol=0)
    for exp, w in zip(reg.explainers.values(), weights, strict=True):
        assert exp.shap_values.call_count == int(w > 0)
    for action in ("REVIEW", "BLOCK"):
        top = reg.reasons("champion", row, action)
        np.testing.assert_allclose(
            [x["contribution"] for x in top], expected[np.argsort(-abs(expected))[:3]], atol=1e-5, rtol=0
        )


def test_strict_promotion():
    from ml.src.evaluate_v1_2 import GATES, promote

    assert len(GATES) == 7
    ok = dict.fromkeys(GATES, True)
    rc = {"loss": 100, "bias": 0.75}
    candidate = {"loss": 99, "bias": 0.92, "checks": ok}
    assert promote(rc, [candidate, dict(candidate, loss=95)]) is candidate
    for key in ok:
        assert promote(rc, [dict(candidate, checks={**ok, key: False})]) is rc
    assert promote(rc, [dict(candidate, loss=101), dict(candidate, bias=0.74), dict(candidate, checks={})]) is rc


def test_gpu_proof():
    from ml.src.evaluate_v1_2 import GPU, digest

    metrics = json.loads(GPU.read_text(encoding="utf-8"))
    for name in ("ieee-cis", "ulb"):
        m = metrics[name]
        assert m["parity_n"] == 1000 and m["max_abs_diff"] < 1e-5
        assert m["bytes"] < 500000 and m["device"].startswith("cuda:")
        assert m["sha256"] == digest(ROOT / m["path"])
