import numpy as np
import pytest


def test_weighted_calibrators():
    from ml.src.evaluate_v1_2 import calibrations
    from ml.src.pack_serving import portable_calibration

    raw = np.tile([0.03, 0.23, 0.48, 0.96], 25)
    y = np.tile([0, 1, 0, 1], 25)
    a = np.tile([5.0, 10.0, 1000.0, 2400.0], 25)
    with pytest.raises(ValueError):
        calibrations(raw, y, a, split="holdout")
    candidates = calibrations(raw, y, a, split="validation")
    assert len(candidates) == 6
    assert not np.allclose(candidates["isotonic/log1p"].predict(raw), candidates["isotonic/unweighted"].predict(raw))
    grid = np.linspace(0, 1, 1001)
    for cal in candidates.values():
        np.testing.assert_allclose(portable_calibration(cal).predict(grid), cal.predict(grid), atol=1e-12, rtol=0)


def test_blend_numerical_parity():
    from backend.app.ml.serving import Registry
    from shared.feature_spec import ROOT

    reg = Registry(ROOT / "ml/artifacts/v20/runtime")
    x = np.zeros((1000, 16), dtype=np.float32)
    x[:, 0] = np.linspace(0, 2500, 1000)
    maps = reg.calibrators
    predictions = [
        maps[k].predict(reg.sessions[k].run(None, {"features": x})[0][:, 1].astype(float))
        for k in ("champion", "challenger")
    ]
    for w in (0, 0.3, 1):
        result = reg.blend(x, w, maps)
        assert np.max(np.abs(result - (w * predictions[0] + (1 - w) * predictions[1]))) < 1e-5
    with pytest.raises(ValueError):
        reg.blend(x, -0.1, maps)


def test_validation_constraint_and_gate():
    from ml.src.evaluate_v1_2 import choose, eligible

    rows = [{"loss": 1, "bias": 0.3}, {"loss": 3, "bias": 0.9}, {"loss": 2, "bias": 1.1}]
    assert choose(rows, 0.7) == rows[-1]
    assert not eligible({"pr_auc": False}, 100, 0.75, 95, 0.9)
    assert not eligible({"pr_auc": True}, 100, 0.75, 101, 0.7)
    assert eligible({"pr_auc": True}, 100, 0.75, 95, 0.7)
    assert eligible({"pr_auc": True}, 100, 0.75, 101, 0.9)


def test_replay_order_and_coverage():
    from ml.src.drift_monitor import chronological_windows

    times = np.array([1, 1, 2, 4, 5, 7, 9, 11, 12])
    parts = chronological_windows(times)
    assert [len(p) for p in parts] == [3, 2, 2, 2]
    np.testing.assert_array_equal(np.concatenate(parts), np.arange(len(times)))
    with pytest.raises(ValueError):
        chronological_windows(times[::-1])


@pytest.mark.asyncio
async def test_bounded_shadow_backlog():
    from unittest.mock import Mock

    from backend.app.services.shadow_runner import ShadowRunner

    errors = Mock()
    runner = ShadowRunner(None, None, errors)
    try:
        # Enqueue without yielding. The worker cannot drain while producers own the loop.
        for i in range(3 * (150 + 20)):
            runner.submit(i, "v", "challenger", None, 1, None)
        assert runner.queue.qsize() == 510
        errors.inc.assert_not_called()
        assert 510 <= runner.queue.maxsize <= 1024
        for i in range(runner.queue.maxsize - 509):
            runner.submit(i, "v", "challenger", None, 1, None)
        errors.inc.assert_called_once()
    finally:
        while not runner.queue.empty():
            runner.queue.get_nowait()
            runner.queue.task_done()
        await runner.close()
