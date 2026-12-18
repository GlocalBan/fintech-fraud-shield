"""Offline evidence only. No archive, service or persistent experiment state."""

import json

import numpy as np
import pytest

from ml.src import contextual_ope as ope
from ml.src import contextual_study as study
from ml.src import debiased_retrain as dr
from ml.src import delayed_feedback as df
from ml.src import sequential_evaluation as seq
from ml.src.contextual_exploration import config
from scripts.ml_test_score_audit import audit


@pytest.fixture(autouse=True)
def no_archive(monkeypatch):
    monkeypatch.setattr(df, "load_archive", lambda *a, **k: pytest.fail("Holdout forbidden in v3.2"))


def test_signed_logging_risk():
    loss = ope.normalize_bandit_loss([0.0, 5.0, 10.0], 0.0, 10.0)
    np.testing.assert_allclose(loss, [-1, -0.5, 0])
    assert ope.crm_objective(loss, np.ones(3), 1.0) < 0
    for values, low, high in [
        ([1], 0, 0),
        ([1], 2, 1),
        ([11], 0, 10),
        ([-1], 0, 1),
        ([np.nan], 0, 1),
        ([0], 0, np.inf),
    ]:
        with pytest.raises(ValueError):
            ope.normalize_bandit_loss(values, low, high)


def test_ratios_and_support():
    # Logging quantiles 0.5 / 0.1625 cap the third ratio at 40/13.
    m = 40 / 13
    result = ope.estimate_contextual_risk(
        [0, 1, 1, 0],
        [0.5, 0.25, 0.125, 0.5],
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0, 1]],
        [1, 2, 3, 4],
        support_mask=[True] * 4,
    )
    assert result["cap"] == pytest.approx(m, abs=1e-12)
    assert result["zero_fraction"] == 0.25 and result["unsupported_fraction"] == 0
    clipped = [(5 + 3 * m) / 4, (5 + 3 * m) / (3 + m), (3 + m) ** 2 / (5 + m * m)]
    for name, expected in [("raw", [17 / 4, 17 / 7, 49 / 21]), ("clipped", clipped)]:
        np.testing.assert_allclose([result[name][k] for k in ("ips", "snips", "ess")], expected, rtol=0, atol=1e-12)
    missing = ope.estimate_contextual_risk([0, 1], [0.2, 0], [0.5, 0.5], [1, np.nan], support_mask=[True, False])
    assert missing["status"] == "NO_EVIDENCE" and missing["unsupported_fraction"] == 0.5
    assert "raw" not in missing
    for p, q in [([0, 0.5], [0.5, 0.5]), ([0.5, 0.5], [0, 0]), ([0.4, 0.2], [1.2, 0.5]), ([1, 0.4], [0.8, 0.6])]:
        with pytest.raises(ValueError):
            ope.estimate_contextual_risk([0, 1], p, q, [0, 1], support_mask=[True, True])


def test_policy_and_paired_blocks():
    study = ope.policy_experiment(42, 20, n=4200)
    assert set(study["arms"]) == {"poem", "ips", "plugin_mar"}
    for policy in ("ips", "poem"):
        est = study["arms"][policy]["ope"]
        assert est["raw"]["ips"] > est["clipped"]["ips"]
    for row in study["arms"].values():
        assert 0 < row["ess"] <= 2100 + 1e-9
        assert 0 <= row["ncp"] <= 1 and row["usd"] > 0
    assert study["logging_crm"] < 0
    assert ope.paired_interval(np.zeros(12), 20, 42) == [0, 0]
    assert ope.paired_interval(np.ones(12), 20, 42) == [12, 12]
    json.dumps(study, allow_nan=False)


def test_accumulation_against_replacement():
    cfg = config()
    panel = dr.synthetic_panel(cfg, 24000)
    result = ope.panel_study(panel, cfg, 20)
    assert len(result["generations"]) == 3
    assert np.all(np.diff(result["verified"]) > 0)
    assert result["canary"] > 0 and result["fit_end"] < 137 * df.DAY
    for row in result["generations"]:
        assert row["replacement_n"] < row["accumulation_n"]
        assert set(row["ci"]) == {"recall", "high_risk_recall", "ap", "ece", "usd"}
        for metric, ci in row["ci"].items():
            assert len(ci) == 2 and ci[0] <= ci[1]
            assert np.isfinite(row["accumulation"][metric])
    assert result["h8"]["naive"]["ci"] == [0, 0]
    assert set(result["h8"]) == set(dr.ARMS)
    with pytest.raises(ValueError):
        ope.panel_study(panel, {**cfg, "canary_days": [119, 149]}, 20)


def test_contraction_never_imputes():
    scores = np.array([0.5, 0.3, 0.2, 0.8, 0.1])
    observed = np.array([np.nan, 1, 0, 1, np.nan])
    assert seq.contraction_evaluate(scores, observed, 0.4) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        seq.contraction_evaluate(scores, observed, 0.8)
    panel = seq.investigator_panel(42, 4000, 1.0)
    risk = 0.9 * panel.x[:, 0] - 0.55 * panel.x[:, 1]
    np.testing.assert_array_equal(panel.accepted, risk + panel.z < np.where(panel.high, 2.4, -0.6))
    noisy = seq.investigator_panel(42, 4000, 1.0, stochastic=True)
    np.testing.assert_array_equal(noisy.y, panel.y)
    assert np.any(noisy.accepted != panel.accepted)
    assert panel.x.shape == (4000, 2)
    assert not np.shares_memory(panel.x, panel.z)
    assert not np.any(np.all(panel.x == panel.z[:, None], axis=0))
    assert panel.accepted[panel.high].mean() > panel.accepted[~panel.high].mean()
    rows = seq.contraction_study(42, 4000)
    assert [row["beta"] for row in rows] == [0.0, 0.5, 1.0, 2.0]
    assert all(0 <= row[k] < 1 for row in rows for k in ("contraction", "imputation", "blind_dr"))


def test_sequential_raw_decision_and_running_minimum():
    fam = seq.SequentialFamily(2)
    raw = seq.Decision("BLOCK", "REVIEW")
    unchanged = seq.Decision("BLOCK", "BLOCK")
    previous = np.ones(2)
    for i in range(100):
        fam.update(0, raw, unchanged, i % 2, 25.0)
        fam.update(1, seq.Decision("APPROVE", "APPROVE"), raw, int(i < 60), 25.0)
        assert np.all(fam.p_star <= previous)
        previous = fam.p_star.copy()
    assert fam.p_star[0] == 1.0 and fam.tests[0].total == 0
    assert 0 < fam.p_star[1] < fam.tests[1].result().p_value
    assert np.all(np.isfinite(fam.log_lr))
    fam.tests[1].total = np.inf
    with pytest.raises(ValueError):
        fam.update(1, raw, raw, 0, 25.0)


def test_adjustments_and_empirical_fdr():
    p = [0.04, 0.001, 0.03]
    np.testing.assert_allclose(seq.adjust(p, "BH"), [0.04, 0.003, 0.04])
    np.testing.assert_allclose(seq.adjust(p, "BY"), np.array([0.04, 0.003, 0.04]) * 11 / 6)
    with pytest.raises(ValueError):
        seq.adjust([np.nan], "BY")
    path = np.array([[1.0, 1.0], [0.01, 1.0], [0.01, 0.01]])
    assert seq.first_fdp(path, 1, "BH") == 1
    assert seq.first_fdp(path[:1], 1, "BY") == 0
    trials = seq.fdr_study(42, 12)
    assert set(trials) == {"global_null", "mixed", "correlated"}
    for row in trials.values():
        assert all(0 <= row[method] <= 1 for method in ("BH", "BY"))
        assert row["by_count"] <= row["bh_count"]
        assert all(0 <= row[k] <= 1 for k in ("BH_early", "BY_early"))
    assert trials["mixed"]["by_count"] > 0


def test_fast_pipeline_and_governance():
    result = study.run_study(fast=True)
    assert set(result["verdicts"]) == {"H6", "H7", "H8", "H9", "H10"}
    assert result["verdicts"]["H6"] == "INSUFFICIENT_EVIDENCE"
    assert study.direction([-5, 1]) == "INSUFFICIENT_EVIDENCE"
    assert study.direction([1, 2]) == "FALSIFIED"
    assert study.direction([-2, -1]) == "PASS"
    assert "L2_TEST_PROOF (Offline Contextual Simulation)" in study.markdown(result)
    assert "NOT_VERIFIED" in study.markdown(result)
    json.dumps(result, allow_nan=False)
    report = audit()
    scores = {r["id"]: r["score"] for r in report["tests"]}
    assert scores["Model 2"] == 0 and scores["Model 4"] == 0.5 and report["overall_score"] == 3
    gaps = report["production_observation_gap"]
    assert len(gaps) == 5 and set(gaps.values()) == {"NOT_VERIFIED"}
