"""Offline controls for decision-focused learning, calibration and release gates."""

import sys

import numpy as np
import pytest

from ml.src import delayed_feedback as df
from ml.src import dfl_causal_study as study
from ml.src import slice_quality_gate as gate
from ml.src import streaming_entity_graph as graph
from ml.src import tail_dfl as tail
from ml.src.contextual_ope import _usd
from scripts.ml_test_score_audit import audit
from shared.decision_policy import evaluate_batch, evaluate_decision


def test_policy_costs_and_ties():
    for amount in (0, 25, 499.99, 500, 921.13):
        for y, expected in enumerate(([0, 5, 25], [amount, 4 + 0.2 * amount, 0])):
            costs = tail.realized_cost_vector(y, amount)
            oracle = list(evaluate_decision(y, amount).expected_losses.values())
            assert np.max(abs(costs - expected)) < 1e-12
            assert np.max(abs(costs - oracle)) < 1e-12
    assert tail.min_action([[0, 0, 0], [1, 1, 2], [2, 1, 1]]).tolist() == [2, 1, 2]
    review, block, _ = evaluate_decision(0, 500).effective_breakpoints
    assert evaluate_batch([review, block], [500, 500])[0].tolist() == ["REVIEW", "BLOCK"]


def test_spo_exact_and_subgradient():
    true = tail.realized_cost_vector([1, 0], [600, 720])
    assert np.all(tail.spo_plus_loss_and_grad(true, true)[0] == 0)
    rng = np.random.default_rng(42)
    assert np.all(tail.spo_plus_loss_and_grad(rng.normal(size=(2, 3)), true)[0] >= 0)
    for pred, costs in zip(np.array([[2.0, 8.0, 27.0], [50.0, 34.0, 2.0]]), true, strict=True):
        value, grad = tail.spo_plus_loss_and_grad(pred, costs)
        assert value == (2 * pred - costs)[costs.argmin()] - min(2 * pred - costs)

        def loss(delta, pred=pred, costs=costs):
            return tail.spo_plus_loss_and_grad(pred + delta, costs)[0]

        numeric = [(loss(e) - loss(-e)) / 2e-5 for e in np.eye(3) * 1e-5]
        np.testing.assert_allclose(grad, numeric, atol=1e-7)


def test_misspecified_tail_and_localization():
    cfg = graph.config()
    train, cal, evaluation = tail.control(cfg)
    with pytest.raises(ValueError):
        tail.fit(evaluation, cal, cfg)
    with pytest.raises(ValueError):
        tail.fit(train, evaluation, cfg)
    model = tail.fit(train, cal, cfg, control=True)
    x = evaluation.x.copy()
    x[:5, 0] = [24.99, 25, 100, 499.99, 500]
    assert tail.bins(x[:5, 0]).tolist() == [0, 1, 2, 2, 3]
    p = model.predict(x)
    body = x[:, 0] < 500
    baseline = p[tail.BASELINE]
    for arm in tail.DFL:
        assert np.array_equal(p[arm][body], baseline[body])
        assert p[arm][body].tobytes() == baseline[body].tobytes()
        assert np.array_equal(
            evaluate_batch(p[arm][body], x[body, 0])[0], evaluate_batch(baseline[body], x[body, 0])[0]
        )
    scores = model.predict(evaluation.x)

    def regret(arm, mask):
        return _usd(evaluation.y, evaluation.x[:, 0], scores[arm])[1][mask].sum()

    body = evaluation.x[:, 0] < 500
    assert all(regret(arm, body) == regret(tail.BASELINE, body) for arm in tail.DFL)
    assert min(regret(arm, ~body) for arm in tail.DFL) < regret(tail.BASELINE, ~body)
    row = tail.tail_metrics(evaluation, scores[tail.IVAP], scores[tail.BASELINE], cfg, 30)
    assert row["bias_ratio"] == pytest.approx(scores[tail.IVAP][~body].sum() / evaluation.y[~body].sum())
    assert row["abs_bias"] == abs(row["bias_ratio"] - 1)
    assert all(0 <= row[k] <= 1 for k in ("ece", "pr_auc", "high_risk_recall"))
    assert len(row["ni_ci"]) == 2 and row["usd"] == pytest.approx(regret(tail.IVAP, ~body))


def test_ivap_sparse_fallback():
    amount = np.repeat([10, 50, 120, 500], 20)
    y = np.r_[np.zeros(20), np.ones(20), np.arange(20) == 1, np.arange(20) % 2]
    p = np.linspace(0.01, 0.9, 80)
    maps = tail.mondrian(p, amount, y, 10)
    assert maps.status == ["INSUFFICIENT_EVIDENCE"] * 3 + ["FITTED"]
    calibrated = maps.predict(p, amount)
    assert np.array_equal(calibrated[:60], p[:60])
    assert not np.array_equal(calibrated[60:], p[60:])


@pytest.mark.parametrize("target", ["amount:>=500", "ProductCD:R", "P_emaildomain:focus.test"])
def test_hidden_regression(target):
    panel, groups, base, candidate = gate.injection(target, graph.config())
    out = gate.check(panel, groups, candidate, base, graph.config(), 30)
    assert out["delta"] < 0
    assert abs(out["delta"]) < 0.02 * _usd(panel.y, panel.x[:, 0], base)[1].sum()
    assert out["tier1"] == []
    assert out["tier2"] == [target]
    assert out["verdict"] == "FALSIFIED"
    assert out["slices"][target]["margin_ci"][0] > 0
    assert {key.split(":")[0] for key in out["slices"]} == {"ProductCD", "P_emaildomain", "amount", "graph", "history"}


def test_projected_spo(monkeypatch):
    cfg = graph.config()
    _, cal, _ = tail.control(cfg)
    mask = cal.x[:, 0] >= 500
    x, y = cal.x[mask, :6], cal.y[mask]
    p = np.full(len(y), 0.32)
    oracle = tail.spo_plus_loss_and_grad
    objectives = []

    def observe(costs, true):
        assert np.all((costs[:, 0] >= 0) & (costs[:, 0] <= x[:, 0]))
        loss, grad = oracle(costs, true)
        objectives.append(loss.mean())
        return loss, grad

    monkeypatch.setattr(tail, "spo_plus_loss_and_grad", observe)
    for _ in range(2):
        objectives.clear()
        residual = tail._spo(x, p, y, cfg["tail"])
        assert len(objectives) == 256
        scores = np.clip(p + residual(x), 0, 1)
        assert np.isfinite(scores).all()
        loss = oracle(evaluate_batch(scores, x[:, 0])[1], tail.realized_cost_vector(y, x[:, 0]))[0]
        assert loss.mean() < objectives[0]
        if _ == 0:
            first = scores
        else:
            assert np.array_equal(scores, first)


def test_calibration_support():
    cfg = graph.config()
    train, cal, _ = tail.control(cfg)
    y = cal.y.copy()
    y[cal.x[:, 0] >= 500] = 0
    with pytest.raises(ValueError, match="calibration tail"):
        tail.fit(train, tail.Panel(cal.t, cal.x, y), cfg)


def test_absent_band():
    class Missing:
        def bounds(self, scores):
            pytest.fail("Absent band queried")

    p = np.array([0.2, 0.3])
    assert np.array_equal(tail.Mondrian({3: Missing()}).predict(p, np.array([10, 30])), p)


def test_guardrails_and_support():
    cfg = graph.config()
    panel, groups, base, _ = gate.injection("amount:>=500", cfg)

    def assess(p):
        return gate.check(panel, groups, p, base, cfg, 30)

    row = assess(base)
    assert row["slices"]["graph:missing-edge"]["status"] == "EMPTY"
    assert row["slices"]["ProductCD:UNKNOWN"]["status"] == "EMPTY"
    assert row["verdict"] == "PASS"
    negatives = panel.y == 0
    rare = gate.check(panel, {"negatives": negatives}, base, base, cfg, 30)
    assert rare["slices"]["negatives"]["status"] == "NO_EVIDENCE"
    assert rare["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert "BLOCK" in assess(np.zeros_like(base))["tier1"]
    assert "BLOCK" in assess(np.ones_like(base))["tier1"]
    assert "REVIEW" in assess(np.full_like(base, 0.1))["tier1"]
    for p in (0.001, 0.2):
        scores = base.copy()
        scores[panel.x[:, 0] >= 500] = p
        assert "amount:>=500" in assess(scores)["tier1"]
    names = gate.vocabulary(["a", "b", "a", ""], ["W", "C", "C", "W"], 1)
    x = np.array([[10, 0, 0], [30, 0, 2], [500, 0, 3]])
    slices = gate.slices(x, ["", "a", "b"], ["C", "W", "Z"], ["missing-edge", "saturated", "normal"], names)
    assert slices["P_emaildomain:OTHER"].tolist() == [False, False, True]
    assert slices["P_emaildomain:MISSING"][0] and slices["ProductCD:UNKNOWN"][2]
    assert slices["history:sparse"][1] and slices["history:cold-start"][0]
    assert slices["graph:saturated"][1] and slices["history:established"][2]


def test_offline_pipeline(monkeypatch):
    monkeypatch.setattr(df, "load_archive", lambda *args, **kwargs: pytest.fail("Forbidden archive"))
    monkeypatch.setattr(study, "canary_frame", lambda *args: pytest.fail("Fast profile must stay synthetic"))
    result = study.run_study(fast=True)
    assert "torch" not in sys.modules
    assert result["torch_imported"] is False
    assert set(result["verdicts"]) == {"H11", "H12", "H13", "H14", "H15"}
    assert result["injections"]["caught"] == 3
    for window in ("eval", "canary"):
        rows = result[window]["arms"]
        assert set(rows) == {tail.BASELINE, *tail.DFL, tail.IVAP, "graph_2hop_causal_mixup"}
        assert all(rows[arm]["body_mismatches"] == 0 for arm in tail.DFL)
    assert "NOT_VERIFIED" in study.render(result)
    evidence = audit()
    points = {r["id"]: r["score"] for r in evidence["tests"]}
    assert (points["Model 2"], points["Model 4"], points["Model 6"]) == (0, 0.5, 1.0)
    assert evidence["overall_score"] == 3.0
    assert list(evidence["production_observation_gap"].values()) == ["NOT_VERIFIED"] * 5
