"""Chronological training, delayed labels and immutable generation history."""

from dataclasses import replace

import numpy as np
import pytest

from ml.src import debiased_retrain as dr
from ml.src import delayed_feedback as df
from ml.src.contextual_exploration import config


@pytest.fixture(autouse=True)
def forbid_archive(monkeypatch):
    monkeypatch.setattr(df, "load_archive", lambda *a, **kw: pytest.fail("Holdout access"))


def test_mature_feedback_inclusion(monkeypatch):
    panel = dr.synthetic_panel(config(), 9000)
    seen = []
    predict = dr._predict

    def record(x, y, target, cfg, weights=None):
        seen.append((x, weights))
        return predict(x, y, target, cfg, weights)

    monkeypatch.setattr(dr, "_predict", record)
    fit = dr.fit_generation(panel, config(), 0, panel.x[-10:])
    mature = panel.t < 59 * df.DAY
    assert (mature & panel.review).any()
    np.testing.assert_array_equal(seen[-1][0], panel.x[mature])
    np.testing.assert_array_equal(seen[-2][0], panel.x[panel.review & (panel.t < 82 * df.DAY)])
    assert seen[-1][1] is None and seen[-2][1] is None
    np.testing.assert_array_equal(fit.predictions["dual_classifier"], 0.5 * fit.feedback + 0.5 * fit.delayed)


def test_time_isolation():
    cfg = config()
    panel = dr.synthetic_panel(cfg, 12000)
    now = 92 * df.DAY
    future = panel.t.searchsorted(now)
    panel.t[future] = now + 1
    target = panel.x[future : future + 20].copy()
    a = dr.fit_generation(panel, cfg, 0, target)
    assert panel.t[a.aux].max() + 33 * df.DAY < panel.t[a.recent].min()
    assert 7 <= a.elapsed.min() <= a.elapsed.max() <= 14
    hidden = a.recent[panel.delay[a.recent] > a.elapsed * df.DAY]
    assert len(hidden)
    panel.y[hidden] ^= 1
    panel.y[future:] ^= 1
    panel.x[future:] = 10000
    panel.delay[future:] = 1
    panel.review[future:] = True
    b = dr.fit_generation(panel, cfg, 0, target)
    for field in ("aux", "recent", "dp", "rn", "base", "elapsed"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    for arm in a.predictions:
        np.testing.assert_array_equal(a.predictions[arm], b.predictions[arm])
        for left, right in zip(a.training[arm], b.training[arm], strict=True):
            np.testing.assert_array_equal(left, right)


def test_weight_equations_and_streams():
    np.testing.assert_allclose(dr.fnw_weights([0, 1], [0.4, 0.4]), [0.84, 1.4])
    np.testing.assert_allclose(dr.es_weights([0, 1], [0.2, 0.2], [0.7, 0.7]), [0.84, 1.2])
    np.testing.assert_allclose(dr.fnc([0, 0.2, 0.8, 1]), [dr.EPS, 0.25, 1 - dr.EPS, 1 - dr.EPS])
    with pytest.raises(ValueError):
        dr.fnw_weights([1], [np.nan])
    panel = dr.synthetic_panel(config(), 9000)
    fit = dr.fit_generation(panel, config(), 1, panel.x[-50:])
    for probability in (fit.dp, fit.rn, fit.base):
        assert np.all((probability >= dr.EPS) & (probability <= 1 - dr.EPS))
    ids, labels, _ = fit.training["naive"]
    assert np.all(labels[np.isin(ids, fit.recent[panel.delay[fit.recent] > fit.elapsed * df.DAY])] == 0)
    assert np.unique(ids).size == ids.size
    for arm, (idx, _, weights) in fit.training.items():
        records = list(dr.training_records(panel, fit, 1, arm, config()))
        assert len({(r.event_id, r.label_source) for r in records}) == len(idx)
        assert all(r.is_synthetic and r.available_at <= 103 * df.DAY for r in records)
        np.testing.assert_array_equal([r.sample_weight for r in records], weights)
        assert np.all(np.isfinite(weights) & (weights > 0) & (weights <= 2))
        assert np.all(weights[panel.review[idx]] == 1)
        assert panel.t[idx].max() < 103 * df.DAY
        if arm in ("es_dfm", "fnw"):
            assert len(idx) > len(ids)
    np.testing.assert_allclose(fit.predictions["dual_classifier"], 0.5 * fit.feedback + 0.5 * fit.delayed)


def test_accumulation():
    first = dr.Record("a", 10, 20, "review", 1, 0, "base", "1.1", 1.0, 1.0, 1.0, False, 1)
    extra = replace(first, event_id="b", generation=1, label_source="synthetic", is_synthetic=True)
    assert dr.audit_generation_provenance([[first], [first, extra], [first, extra]]) == [1, 2, 2]
    for final in (
        [extra],
        [first, extra, first],
        [first, replace(extra, is_synthetic=False, label_source="review")],
        [replace(first, label=0), extra],
        [first, replace(extra, label_source="mature")],
    ):
        with pytest.raises(ValueError):
            dr.audit_generation_provenance([[first], [first, extra], final])


def test_canary_and_comparison():
    cfg = config()
    train = np.column_stack([np.arange(100)] * 3)
    rare = np.array([[99, 0, 0], [99, 0, 99], [5, 0, 0]])
    assert dr.build_rare_tail_canary_mask(train, rare).tolist() == [True, False, False]
    panel = dr.synthetic_panel(cfg, 24000)
    study = dr.comparison(panel, cfg)
    assert len(study["verified"]) == 3 and np.all(np.diff(study["verified"]) > 0)
    assert max(study["fit_end"]) < 137 * df.DAY and study["canary"] > 0
    assert set(study["metrics"]) == {"naive", "fnw", "fnc", "es_dfm", "dual_classifier"}
    for metrics in study["metrics"].values():
        assert set(metrics) == {"ap", "ece", "brier", "cp", "ncp", "usd"}
        assert all(np.isfinite(v) and 0 <= v <= 1 for k, v in metrics.items() if k != "usd")
        assert metrics["usd"] > 0
    with pytest.raises(ValueError):
        dr.comparison(panel, {**cfg, "canary_days": [119, 149]})
    with pytest.raises(ValueError):
        dr.comparison(panel, {**cfg, "calibration_days": [137, 149]})
