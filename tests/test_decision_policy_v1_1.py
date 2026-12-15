import json

import numpy as np
import pytest

from shared.feature_spec import ROOT


def test_policy_contract():
    from scripts.verify_contracts import validate_policy

    spec = json.loads((ROOT / "contracts/decision-policy.json").read_text(encoding="utf-8"))
    assert spec["policy_version"] == "1.1"
    validate_policy(spec)
    for key, value in (("review_ops_cost", 0), ("review_miss_rate", 1), ("block_fp_cost", 26)):
        with pytest.raises(ValueError):
            validate_policy({**spec, key: value})
    with pytest.raises(ValueError):
        validate_policy({**spec, "guardrails": {**spec["guardrails"], "min_block_rate_holdout": 0}})


def test_direction_and_invariance():
    from shared.decision_policy import POLICY, evaluate_decision

    actions = ["APPROVE", "REVIEW", "BLOCK"]
    amounts = [0, 0.01, 2, 5, 6.66, 100 / 15, 6.67, 20, 100, 500, 2000, 1e6]
    grid = np.array(
        [[actions.index(evaluate_decision(p, a, POLICY).action) for a in amounts] for p in np.linspace(0, 1, 1001)]
    )
    assert (grid[0] == 0).all() and (grid[-1, 1:] == 2).all()
    assert (np.diff(grid, axis=0) >= 0).all() and (np.diff(grid, axis=1) >= 0).all()
    assert not (grid[:, :6] == 1).any()
    for i in range(7, 11):
        assert set(grid[:, i]) == {0, 1, 2}
    for a in [6.66, 100 / 15, 6.67, 100]:
        r, b, direct = evaluate_decision(0.1, a, POLICY).effective_breakpoints
        assert (r, b, direct) == pytest.approx((5 / (1 + 0.8 * a), 20 / (24 + 0.2 * a), 25 / (25 + a)))
        assert evaluate_decision((r + b) / 2, a, POLICY).action == "REVIEW" if a > 100 / 15 else r >= b - 1e-15
        assert evaluate_decision(max(b, direct), a, POLICY).action == "BLOCK"
    assert evaluate_decision(5 / 81, 100, POLICY).action == "REVIEW"
    assert evaluate_decision(25 / 30, 5, POLICY).action == "BLOCK"


def test_parity():
    from shared.decision_policy import POLICY, evaluate_batch, evaluate_decision

    rng = np.random.default_rng(42)
    p, a = rng.random(1000), rng.uniform(0, 5000, 1000)
    actions, losses = evaluate_batch(p, a, POLICY)
    for i, (prob, amount) in enumerate(zip(p, a, strict=True)):
        d = evaluate_decision(float(prob), float(amount), POLICY)
        expected = [prob * amount, 4 + (1 - prob) + 0.2 * prob * amount, 25 * (1 - prob)]
        assert d.action == actions[i] == ["APPROVE", "REVIEW", "BLOCK"][np.argmin(expected)]
        assert [d.expected_losses[k] for k in ("approve", "review", "block")] == pytest.approx(expected, abs=1e-12)
        np.testing.assert_allclose(losses[i], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("p,a", [(-0.1, 1), (1.1, 0), (0, -1), (float("nan"), 100), (1, float("inf"))])
def test_invalid_inputs(p, a):
    from shared.decision_policy import POLICY, evaluate_batch, evaluate_decision

    with pytest.raises(ValueError):
        evaluate_decision(p, a, POLICY)
    with pytest.raises(ValueError):
        evaluate_batch([p], [a], POLICY)
