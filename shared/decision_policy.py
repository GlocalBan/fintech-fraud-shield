"""Amount-aware v1.1 policy. Single-request evaluation needs only the standard library."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple


@dataclass(frozen=True)
class DecisionPolicyV11:
    fn_loss_multiplier: float
    review_ops_cost: float
    review_fp_friction_cost: float
    review_miss_rate: float
    block_fp_cost: float


class Decision(NamedTuple):
    action: str
    expected_losses: dict[str, float]
    effective_breakpoints: tuple[float, float, float]


def validate_policy(spec):
    if (spec["policy_version"], spec["version"], spec["currency"], spec["mode"], spec["tie_break"]) != (
        "1.1",
        "1.1",
        "USD",
        "amount_aware_expected_loss",
        ["BLOCK", "REVIEW", "APPROVE"],
    ):
        raise ValueError("Unexpected policy contract")
    params = [spec[key] for key in DecisionPolicyV11.__dataclass_fields__]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in params) or params != [1, 4, 1, 0.2, 25]:
        raise ValueError("Unexpected v1.1 costs")
    fn, ops, friction, miss, block = params
    # BR=(block-friction-ops)/(block-friction+miss*fn*A). For every A>0
    # the denominator exceeds the strictly positive numerator by ops+miss*fn*A.
    slope = fn * ((1 - miss) * block - friction - ops)
    if not (0 < ops < block - friction and 0 < miss < 1 and slope > 0 and ops * block / slope == 100 / 15):
        raise ValueError("Invalid dominance or review crossover")
    g = spec["guardrails"]
    if not (
        0 < g["min_block_rate_holdout"] <= g["max_block_rate_holdout"] < 1
        and 0 < g["max_review_rate_holdout"] < 1
        and 0 < g["min_slice_calibration_bias_ratio"] < 1 < g["max_slice_calibration_bias_ratio"] < math.inf
    ):
        raise ValueError("Invalid guardrails")
    return DecisionPolicyV11(*params)


SPEC = json.loads((Path(__file__).resolve().parents[1] / "contracts/decision-policy.json").read_text(encoding="utf-8"))
POLICY = validate_policy(SPEC)


def _terms(p, amount, policy, lambda_queue_penalty=0.0):
    if not math.isfinite(lambda_queue_penalty) or lambda_queue_penalty < 0:
        raise ValueError("Expected a finite non-negative queue penalty")
    exposure = policy.fn_loss_multiplier * amount
    ops, friction = policy.review_ops_cost + lambda_queue_penalty, policy.review_fp_friction_cost
    block, miss = policy.block_fp_cost, policy.review_miss_rate
    losses = (p * exposure, ops + friction * (1 - p) + miss * p * exposure, block * (1 - p))
    limits = (
        (ops + friction) / (friction + (1 - miss) * exposure),
        (block - ops - friction) / (block - friction + miss * exposure),
        block / (block + exposure),
    )
    # The lower envelope skips REVIEW at and below the triple intersection.
    slope = (1 - miss) * block - friction - ops
    viable = (exposure > ops * block / slope) if slope > 0 else False
    return losses, limits, viable


def effective_breakpoints(
    amount_usd: float, policy: DecisionPolicyV11 = POLICY, lambda_queue_penalty: float = 0.0
) -> tuple[float, float, float]:
    """Pairwise intersections in order: review/approve, block/review, block/approve."""
    if not 0 <= amount_usd < math.inf:
        raise ValueError("Invalid USD amount")
    return _terms(0.0, amount_usd, policy, lambda_queue_penalty)[1]


def evaluate_decision(
    prob: float, amount_usd: float, policy: DecisionPolicyV11 = POLICY, lambda_queue_penalty: float = 0.0
) -> Decision:
    if not (0 <= prob <= 1 and 0 <= amount_usd < math.inf):
        raise ValueError("Invalid probability or USD amount")
    losses, limits, viable = _terms(prob, amount_usd, policy, lambda_queue_penalty)
    review, block, direct = limits
    if prob >= (block if viable else direct):
        action = "BLOCK"
    elif viable and prob >= review:
        action = "REVIEW"
    else:
        action = "APPROVE"
    return Decision(action, dict(zip(("approve", "review", "block"), losses, strict=True)), limits)


def evaluate_batch(prob, amount_usd, policy=POLICY):
    import numpy as np

    p, a = (np.asarray(x, dtype=np.float64) for x in (prob, amount_usd))
    if p.ndim != 1 or p.shape != a.shape or not np.all((p >= 0) & (p <= 1) & (a >= 0) & np.isfinite(a)):
        raise ValueError("Invalid probability or USD arrays")
    losses, (review, block, direct), viable = _terms(p, a, policy)
    actions = np.where(
        p >= np.where(viable, block, direct), "BLOCK", np.where(viable & (p >= review), "REVIEW", "APPROVE")
    )
    return actions, np.column_stack(losses)
