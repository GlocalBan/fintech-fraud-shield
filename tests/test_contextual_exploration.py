"""Defensive workload controls and eligibility diagnostics."""

import numpy as np
import pytest

from backend.app.services.exploration import evaluate_exploration
from ml.src import contextual_exploration as ce
from shared.decision_policy import effective_breakpoints


def test_ivap_and_cost_geometry():
    cfg = ce.config()
    mapping = ce.calibrate([0.1, 0.1, 0.8, 0.9], [0, 1, 1, 0])
    low, high = mapping.interval(0.1)
    assert 0 <= low <= high <= 1
    for amount, price, viable in [(100, 0, True), (3, 0, False), (20, 15, False)]:
        _, br, direct = effective_breakpoints(amount, lambda_queue_penalty=price)
        boundary = br if viable else direct
        assert ce.active_boundary(amount, price) == pytest.approx(boundary)
        near = ce.contextual_propensity(0.2, 0.4, boundary, amount, price, cfg)
        far = ce.contextual_propensity(0.2, 0.4, 1, amount, price, cfg)
        wide = ce.contextual_propensity(0.1, 0.9, boundary, amount, price, cfg)
        assert 0.005 <= far < near < wide <= 0.05
    for a, b in [(0.9, 0.1), (np.nan, 1), (0, np.inf), (-1, 0.5)]:
        with pytest.raises(ValueError):
            ce.contextual_propensity(a, b, 0.7, 100, 0, cfg)


def test_assignment_parity():
    cfg = ce.config()
    cfg.update(e_min=0.03, e_max=0.03)
    state = ce.BudgetState(cfg, capped=False)
    for i in range(1500):
        key = str(i)
        event = ce.Event(key, i, "card", 15000)
        choice = state.assign(event)
        expected = evaluate_exploration(key, 150, "BLOCK", "model", state.settings)
        assert (choice.decision, choice.is_explored, choice.p_action) == expected
        assert choice.eligible and choice.p_observe == choice.e_effective == choice.e_proposal == 0.03
        assert choice.p_action == (0.03 if choice.is_explored else 0.97)
    assert 0 < state.count < 150
    for event in [ce.Event("r", 1600, "a", 50, source="rule"), ce.Event("big", 1600, "a", 15001)]:
        x = state.assign(event)
        assert x.decision == "BLOCK" and not x.is_explored and not x.eligible
        assert (x.p_action, x.p_observe) == (1.0, 0.0)


@pytest.mark.parametrize(
    ("dimension", "limit"), [("hourly_count", 1), ("hourly_exposure_cents", 15000), ("per_entity_count", 1)]
)
def test_each_limit_and_rollover(dimension, limit):
    cfg = ce.config()
    cfg["budget"][dimension] = limit
    state = ce.BudgetState(cfg)
    for i in range(3000):
        event = ce.Event(str(i), 3599, "card", 15000)
        x = state.assign(event)
        if x.is_explored:
            assert state.assign(event) == x
            assert (state.count, state.cents) == (1, 15000)
            break
    else:
        pytest.fail("Missing deterministic review")
    blocked = state.assign(ce.Event("next", 3599, "card", 1))
    assert blocked.eligible and blocked.e_proposal > 0 and blocked.e_effective == 0
    assert (blocked.decision, blocked.p_action, blocked.p_observe) == ("BLOCK", 1.0, 0.0)
    assert state.assign(ce.Event("new", 3600, "card", 1)).e_effective > 0
    assert state.count <= 1 and state.cents <= 1
    assert state.assign(event) == x
    with pytest.raises(ValueError):
        state.assign(ce.Event(event.event_id, 3599, "other", 100))


def test_capacity_and_efficiency():
    cfg = ce.config()
    stress = ce.capacity_study(cfg)
    for arm in stress.values():
        assert arm["served"] == arm["count"] and arm["final"] == 0
        assert arm["duplicates"] == 0
    capped = stress["capped"]
    assert capped["count"] <= 60 and capped["cents"] <= 300000 and capped["entity_max"] <= 2
    assert capped["breaches"] == 0 and capped["peak"] < stress["static"]["peak"]
    arms = ce.efficiency_study(cfg)
    assert arms["static"]["reviews"] == arms["contextual"]["reviews"] == 60
    for result in arms.values():
        assert 0 < result["ess"] <= 60 + 1e-9 and result["variance"] >= 0
        assert 0 <= result["yield"] <= 1


def test_real_eligibility(monkeypatch):
    monkeypatch.setattr(ce.df, "load_archive", lambda *a: pytest.fail("Holdout access"))
    result = ce.eligibility_probe(ce.config())
    assert 0 <= result["eligible"] <= result["events"]
    assert result["status"] == ("NO_EVIDENCE" if result["eligible"] < 312 else "OK")
